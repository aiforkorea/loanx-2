# apps/loan/ml/training.py

import pandas as pd
import numpy as np
import joblib
import os
import yaml
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from apps.extensions import db
from apps.loan.dbmodels import IneligibleLoanModelFeaturesTarget # 학습 데이터 모델
from apps.loan.ml.preprocessor import create_preprocessing_pipeline
from apps.loan.config.settings import MODEL_BASE_DIR
from apps.loan.ml.model_registry import update_experiment_log

def load_training_data() -> pd.DataFrame:
    """
    DB에서 IneligibleLoanModelFeaturesTarget 데이터를 로드합니다.
    """
    print("--- 1. 학습 데이터 로드 시작 ---")
    try:
        # SQLAlchemy 세션을 이용하여 전체 데이터를 DataFrame으로 로드
        df = pd.read_sql(
            db.session.query(IneligibleLoanModelFeaturesTarget).statement, 
            db.session.bind
        )
        print(f"로드된 데이터 건수: {len(df)}건")
        return df
    except Exception as e:
        print(f"데이터 로드 중 오류 발생: {e}")
        return pd.DataFrame()

def train_new_model(version_tag: str):
    """
    새로운 모델을 훈련, 평가하고 아티팩트를 저장하는 전체 파이프라인입니다.
    """
    start_time = datetime.now()
    
    df = load_training_data()
    if df.empty:
        print("훈련 데이터가 비어 있어 모델 훈련을 중단합니다.")
        return False

    # 1. 데이터 분리 및 전처리 파이프라인 학습
    X = df.drop(columns=['loan_status', 'base_ym', 'applicant_id'])
    y = df['loan_status'].map({'Y': 1, 'N': 0}) # Target 인코딩

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = create_preprocessing_pipeline()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # 2. 모델 훈련 (예시: Logistic Regression)
    print("--- 2. 모델 훈련 시작 (Logistic Regression) ---")
    model = LogisticRegression(random_state=42, solver='liblinear')
    model.fit(X_train_processed, y_train)
    
    # 3. 모델 평가
    y_pred = model.predict(X_test_processed)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    f1_score = report['1']['f1-score']
    
    print(f"--- 3. 모델 평가 완료 ---")
    print(f"정확도 (Accuracy): {accuracy:.4f}")
    print(f"F1 Score (승인 예측): {f1_score:.4f}")
    
    # 4. 모델 아티팩트 저장 (MLOps)
    save_dir = os.path.join(MODEL_BASE_DIR, version_tag)
    os.makedirs(save_dir, exist_ok=True)
    
    # 모델 파일 저장
    joblib.dump(model, os.path.join(save_dir, 'loan_predictor.pkl'))
    # 전처리 파이프라인 저장 (서비스 시 동일한 전처리 적용 보장)
    joblib.dump(preprocessor, os.path.join(save_dir, 'preprocessor.pkl'))
    
    print(f"모델 아티팩트 저장 완료: {save_dir}")

    # 5. 실험 로그 기록 (메타데이터 추적)
    update_experiment_log(
        version_tag=version_tag,
        start_time=start_time,
        end_time=datetime.now(),
        training_size=len(X_train),
        accuracy=accuracy,
        f1_score=f1_score,
        model_type="LogisticRegression"
    )

    return True

if __name__ == '__main__':
    # Flask 앱 컨텍스트 없이 테스트 실행 시 필요
    # from apps import create_app
    # app = create_app('development')
    # with app.app_context():
    #     train_new_model('v_test_local')
    print("training.py는 일반적으로 mlops_views.py를 통해 호출됩니다.")
