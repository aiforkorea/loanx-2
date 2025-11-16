# apps/loan/xai/explainer.py

import pandas as pd
import numpy as np
import joblib
import json
from shap import TreeExplainer, Explainer
import logging
from apps.loan.ml.model_registry import get_active_model_version
from apps.loan.ml import load_model_artifact

# 로거 설정 (logging_setup.py에서 가져옴)
try:
    from apps.loan.monitoring.logging_setup import get_operational_logger
    operational_logger = get_operational_logger()
except ImportError:
    operational_logger = logging.getLogger('xai_explainer')
    operational_logger.setLevel(logging.INFO)

# 전역 변수로 Explainer 인스턴스 저장 (성능 최적화)
GLOBAL_EXPLAINER = None
GLOBAL_FEATURE_NAMES = None


def load_explainer(version_tag: str):
    """
    현재 활성 모델 버전의 Explainer와 Feature Names를 로드합니다.
    """
    global GLOBAL_EXPLAINER
    global GLOBAL_FEATURE_NAMES
    
    # 1. 모델 아티팩트 로드
    model = load_model_artifact(version_tag, 'loan_predictor.pkl')
    preprocessor = load_model_artifact(version_tag, 'preprocessor.pkl')

    if model is None or preprocessor is None:
        operational_logger.error(f"XAI Explainer 로드 실패: 모델 또는 전처리 파이프라인 ({version_tag}) 아티팩트 누락.")
        return False

    try:
        # 2. 전처리 파이프라인에서 최종 특징 이름 추출
        # ColumnTransformer를 거친 최종 특징 이름을 SHAP explainer에 전달해야 함.
        # 이 로직은 ML 라이브러리의 버전에 따라 달라질 수 있으므로, 
        # 안전을 위해 저장된 특징 이름 리스트를 로드하는 것이 이상적입니다.
        # 여기서는 모델이 Tree-based (XGBoost, RF 등)이며 SHAP TreeExplainer를 사용한다고 가정합니다.
        
        # NOTE: LogisticRegression은 LinearExplainer를 사용해야 하지만, 
        # 예시 코드의 일반성을 위해 TreeExplainer 인터페이스를 따르며, 
        # 실제 모델 타입에 따라 적절한 Explainer를 선택해야 합니다.
        
        # LinearModel을 사용한다고 가정하고, TreeExplainer 대신 Explainer (KernelExplainer)를 사용하거나,
        # LogisticRegression에 맞는 SHAP.LinearExplainer를 사용합니다.
        
        # 예시에서는 간결성을 위해 일반적인 SHAP.Explainer로 처리합니다.
        # 실제 환경에서는 `scikit-learn`의 `LogisticRegression`을 사용하므로, 
        # SHAP의 `LinearExplainer`가 가장 적절합니다.
        
        try:
             # Scikit-learn Linear Model용 Explainer 사용
            import shap
            GLOBAL_EXPLAINER = shap.LinearExplainer(model, preprocessor.named_steps['preprocessor'].transform(np.zeros((1, preprocessor.named_steps['preprocessor'].transformers_[0][2].shape[0]))).reshape(1,-1))
            
            # 이진 분류를 위한 특징 이름 재구성 (컬럼명이 복잡하므로, 모델 학습 시점의 컬럼명을 사용해야 함)
            GLOBAL_FEATURE_NAMES = list(preprocessor.named_steps['preprocessor'].get_feature_names_out())

        except Exception as e:
            operational_logger.warning(f"LinearExplainer 로드 실패, 일반 Explainer 시도: {e}")
            # 대체 Explainer (KernelExplainer)
            # GLOBAL_EXPLAINER = Explainer(model.predict, X_train_processed_summary_data) 
            return False # 실제로는 Kernel Explainer 사용이 더 복잡하여 실패 처리

        operational_logger.info(f"XAI Explainer 로드 성공 (버전: {version_tag}).")
        return True

    except Exception as e:
        operational_logger.error(f"Explainer 객체 생성 중 오류 발생: {e}")
        return False


def get_feature_explanations(input_df: pd.DataFrame, version_tag: str) -> str:
    """
    단일 대출 신청 데이터에 대해 SHAP 값을 계산하고 JSON 문자열로 반환합니다.

    Args:
        input_df (pd.DataFrame): 전처리 전의 단일 행 신청 데이터.
        version_tag (str): 사용할 모델 버전 태그.

    Returns:
        str: SHAP 값과 특징 이름을 담은 JSON 문자열.
    """
    global GLOBAL_EXPLAINER
    global GLOBAL_FEATURE_NAMES
    
    if GLOBAL_EXPLAINER is None or get_active_model_version() != version_tag:
        # 모델 버전이 변경되었거나 초기화되지 않은 경우 로드
        if not load_explainer(version_tag):
            return json.dumps({"error": "Explainer 로드 실패. XAI를 제공할 수 없습니다."})

    try:
        # 1. 전처리 파이프라인 로드 및 적용
        preprocessor = load_model_artifact(version_tag, 'preprocessor.pkl')
        if preprocessor is None:
            return json.dumps({"error": "전처리 파이프라인 로드 실패."})
        
        # 전처리는 2차원 배열 형태로 변환됨
        processed_data = preprocessor.transform(input_df)
        
        # 2. SHAP 값 계산
        # processed_data는 numpy 배열 (1, N) 형태여야 함
        shap_values = GLOBAL_EXPLAINER.shap_values(processed_data)[0]
        
        # 3. 결과 정리 및 JSON 직렬화
        explanation = {}
        # 특징 이름과 SHAP 값을 짝지어 딕셔너리로 저장
        for name, value in zip(GLOBAL_FEATURE_NAMES, shap_values):
            explanation[name] = float(value) # NumPy float64를 표준 Python float로 변환

        return json.dumps({
            "explanation_version": version_tag,
            "feature_contributions": explanation
        })

    except Exception as e:
        operational_logger.error(f"SHAP 값 계산 중 오류 발생: {e}", exc_info=True)
        return json.dumps({"error": f"SHAP 계산 중 예외 발생: {str(e)}"})

# =================================================================
# XAI 사용 예시 (api_views.py에서 호출)
# =================================================================

def example_usage_in_api_view(applicant_data: dict, current_version: str):
    """
    API 뷰에서 예측을 수행한 후 XAI 결과를 얻는 예시
    """
    # 1. 입력 데이터를 DataFrame 형태로 변환
    input_df = pd.DataFrame([applicant_data])
    
    # 2. XAI 결과 생성
    xai_json_string = get_feature_explanations(input_df, current_version)
    
    # 3. LoanResult 모델에 저장할 수 있도록 JSON 파싱
    xai_data = json.loads(xai_json_string)
    
    if 'error' in xai_data:
        operational_logger.error(f"XAI 실패: {xai_data['error']}")
        return None
    
    return xai_json_string # LoanResult.xai_scores 필드에 저장

if __name__ == '__main__':
    print("XAI Explainer 모듈은 주로 api_views.py에서 예측 후 호출됩니다.")
    # 로컬 테스트용 더미 데이터
    DUMMY_DATA = {
        'applicant_income': 58490000, 
        'coapplicant_income': 0, 
        'loan_amount': 15000000, 
        'loan_amount_term': 360,
        'credit_history': 1.0, 
        'property_area': 'Urban',
        'gender': 'Male', 
        'married': 'No', 
        'education': 'Graduate', 
        'self_employed': 'No',
        'family_dependents': '0' # LoanApplicantInfo와 CustInfo/FamilyInfo에서 합쳐진 데이터 형태
    }
    
    # 실제 환경에서는 Flask 앱 컨텍스트 내에서 실행되어야 합니다.
    # example_usage_in_api_view(DUMMY_DATA, 'v1.0.0')
