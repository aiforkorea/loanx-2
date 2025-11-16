# apps/loan/ml/__init__.py

import os
import joblib

# MLOps 서브모듈의 기본 디렉토리 경로
ML_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_model_artifact(model_version: str, filename: str):
    """
    특정 버전의 모델 아티팩트 (모델 파일 또는 전처리 파이프라인)를 로드합니다.
    
    Args:
        model_version (str): 로드할 모델 버전 디렉토리 이름 (예: 'v1.1.0').
        filename (str): 로드할 파일 이름 (예: 'loan_predictor.pkl').
    
    Returns:
        로드된 객체 또는 None.
    """
    model_path = os.path.join(ML_BASE_DIR, '..', 'model', model_version, filename)
    if not os.path.exists(model_path):
        print(f"Error: Model artifact not found at {model_path}")
        return None
    try:
        return joblib.load(model_path)
    except Exception as e:
        print(f"Error loading artifact {filename} for version {model_version}: {e}")
        return None
