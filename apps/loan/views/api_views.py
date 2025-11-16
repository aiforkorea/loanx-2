# apps/loan/views/api_views.py

from flask import request, jsonify, current_app
from flask_login import current_user, login_required
import pandas as pd
from datetime import datetime
import json
import uuid
import joblib
import os

from apps.loan.views.user_views import role_required

from .. import loan
from ..dbmodels import IneligibleLoanModelFeaturesTarget, LoanApplicantInfo, LoanResult
from apps.extensions import db
from apps.dbmodels import User
from apps.loan.ml.model_registry import get_active_model_version
from apps.loan.ml import load_model_artifact
from apps.loan.xai.explainer import get_feature_explanations
from apps.loan.monitoring.logging_setup import get_request_logger

request_logger = get_request_logger()


@loan.route('/api/v1/loan/predict', methods=['POST'])
def predict_loan_status():
    """
    ML 예측 API: 대출 신청 데이터를 받아 AI 예측 결과 (LoanResult)를 생성하고 반환합니다.
    (User가 신청할 때, 또는 Expert가 수동 트리거할 때 사용될 수 있습니다.)
    """
    
    # 1. 입력 데이터 유효성 검사
    data = request.get_json(silent=True)
    if not data:
        request_logger.warning("API 요청 오류: JSON 데이터 누락.")
        return jsonify({"status": "error", "message": "JSON 데이터를 제공해야 합니다."}), 400

    required_keys = ['applicant_id', 'applicant_income', 'loan_amount', 'credit_history', 
                     'gender', 'married', 'education', 'self_employed', 'property_area', 
                     'family_dependents', 'loan_amount_term', 'cust_id']
    if not all(k in data for k in required_keys):
        request_logger.warning(f"API 요청 오류: 필수 키 누락. 제공된 키: {list(data.keys())}")
        return jsonify({"status": "error", "message": "필수 입력 필드가 누락되었습니다."}), 400

    # 2. 활성 모델 로드
    version_tag = get_active_model_version()
    model = load_model_artifact(version_tag, 'loan_predictor.pkl')
    preprocessor = load_model_artifact(version_tag, 'preprocessor.pkl')

    if model is None or preprocessor is None:
        request_logger.error(f"예측 실패: 모델 또는 전처리 파이프라인 (v{version_tag}) 로드 불가.")
        return jsonify({"status": "error", "message": "ML 서비스 일시 중단: 모델을 로드할 수 없습니다."}), 503

    try:
        # 3. 데이터 전처리
        input_df = pd.DataFrame([data])
        processed_data = preprocessor.transform(input_df)

        # 4. 예측 수행
        prediction_prob = model.predict_proba(processed_data)[0][1] # 승인(1) 확률
        prediction_class = 'Y' if prediction_prob >= 0.5 else 'N'
        
        # 5. XAI 설명 생성
        xai_scores_json = get_feature_explanations(input_df, version_tag)

        # 6. LoanResult DB에 저장 (C)
        new_result = LoanResult(
            user_id=data['cust_id'],
            service_id=3, # 'loan_prediction' 서비스 ID (apps/dbmodels.py에 정의되어야 함)
            predicted_class=prediction_class,
            prediction_score=float(prediction_prob),
            applicant_id=data['applicant_id'],
            loan_amount=data['loan_amount'],
            applicant_income=data['applicant_income'],
            xai_scores=xai_scores_json,
            model_version=version_tag
        )
        db.session.add(new_result)
        db.session.commit()
        
        # 7. 로깅 및 응답
        request_logger.info(f"[{version_tag}] 예측 완료: ID {data['applicant_id']}, Class: {prediction_class}, Prob: {prediction_prob:.4f}")

        return jsonify({
            "status": "success",
            "applicant_id": data['applicant_id'],
            "predicted_class": prediction_class,
            "prediction_probability": round(prediction_prob, 4),
            "model_version": version_tag,
            "xai_explanation": json.loads(xai_scores_json) # JSON 객체로 반환하여 사용 편의성 높임
        }), 200

    except Exception as e:
        db.session.rollback()
        request_logger.error(f"예측 API 내부 오류: {e}", exc_info=True)
        return jsonify({"status": "error", "message": "예측 처리 중 서버 오류가 발생했습니다."}), 500


@loan.route('/api/v1/mlops/data/export/<version>', methods=['GET'])
@login_required
@role_required('MLOPS')
def export_training_data(version):
    """
    MLOps용: 특정 버전의 학습 데이터 (IneligibleLoanModelFeaturesTarget)를 CSV로 내보내기 (R).
    """
    try:
        # 데이터 로드 (특정 base_ym 또는 전체)
        df = pd.read_sql(
            db.session.query(IneligibleLoanModelFeaturesTarget).statement, 
            db.session.bind
        )
        
        # 응답 준비
        csv_data = df.to_csv(index=False, encoding='utf-8')
        
        response = current_app.response_class(
            csv_data,
            mimetype='text/csv',
            headers={
                "Content-Disposition": f"attachment;filename=loan_ml_data_{version}_{datetime.now().strftime('%Y%m%d')}.csv"
            }
        )
        return response

    except Exception as e:
        request_logger.error(f"데이터 내보내기 오류: {e}")
        return jsonify({"status": "error", "message": "데이터 내보내기 중 오류 발생"}), 500
