# apps/loan/tests/test_model_integrity.py

import pytest
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from apps.loan.tests import trained_artifacts, sample_train_data, preprocessor_pipeline

def test_artifact_existence(trained_artifacts):
    """모델 및 전처리기 파일이 저장되었는지 확인."""
    model_dir, _, _ = trained_artifacts
    
    assert os.path.exists(os.path.join(model_dir, 'loan_predictor.pkl'))
    assert os.path.exists(os.path.join(model_dir, 'preprocessor.pkl'))

def test_artifact_loading(trained_artifacts):
    """저장된 아티팩트가 joblib으로 성공적으로 로드되는지 확인."""
    model_dir, _, _ = trained_artifacts
    
    loaded_model = joblib.load(os.path.join(model_dir, 'loan_predictor.pkl'))
    loaded_preprocessor = joblib.load(os.path.join(model_dir, 'preprocessor.pkl'))
    
    assert isinstance(loaded_model, LogisticRegression)
    assert isinstance(loaded_preprocessor, Pipeline)
    
def test_model_predict_on_valid_input(trained_artifacts, sample_train_data):
    """
    로드된 모델이 유효한 입력 데이터에 대해 예측을 성공적으로 수행하는지 확인.
    (배포 환경에서의 서비스 준비 상태 확인)
    """
    model_dir, _, _ = trained_artifacts
    
    loaded_model = joblib.load(os.path.join(model_dir, 'loan_predictor.pkl'))
    loaded_preprocessor = joblib.load(os.path.join(model_dir, 'preprocessor.pkl'))
    
    # 임의의 단일 샘플 추출 (서비스 API 입력 형태)
    X_test_sample = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id']).iloc[[0]]
    
    # 1. 전처리 파이프라인 적용
    X_processed = loaded_preprocessor.transform(X_test_sample)
    
    # 2. 모델 예측
    prediction = loaded_model.predict(X_processed)
    prediction_proba = loaded_model.predict_proba(X_processed)
    
    # 3. 결과 검증
    assert prediction.shape == (1,)
    assert prediction_proba.shape == (1, 2)
    assert prediction[0] in [0, 1]
    
def test_model_fails_on_missing_features(trained_artifacts, sample_train_data):
    """
    입력 데이터에서 필수 특징이 누락되었을 때 전처리 단계에서 오류가 발생하는지 확인.
    """
    model_dir, _, _ = trained_artifacts
    loaded_preprocessor = joblib.load(os.path.join(model_dir, 'preprocessor.pkl'))
    
    # 필수 컬럼 중 'applicant_income' 제거
    X_invalid = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id', 'applicant_income']).iloc[[0]]

    # ColumnTransformer는 누락된 컬럼에 대해 명시적으로 오류를 발생시키지 않지만,
    # 입력 스키마가 맞지 않을 때 내부적으로 실패하거나(가장 바람직), 
    # 잘못된 결과(덜 바람직)를 내야 합니다.
    # 여기서는 shape 불일치를 통해 유효성 검사가 필요함을 명시합니다.
    
    # NOTE: Scikit-learn의 ColumnTransformer는 입력 컬럼의 순서와 이름을 엄격하게 요구하지 않지만,
    # ML 파이프라인에서는 명시적인 데이터 스키마 검증(예: Pandera)이 선행되어야 합니다.
    
    # 현재 `preprocessor.py`는 `remainder='drop'`을 사용하므로, 
    # 누락된 컬럼은 단순히 무시되고 나머지 컬럼만 변환됩니다. 
    # 이 테스트는 엄격한 스키마 검증이 부족함을 시사합니다.
    
    with pytest.raises(ValueError):
         # 가정: 실제 운영 환경에서는 유효성 검사 로직이 이 단계 전에 누락된 컬럼을 잡아내야 함
         loaded_preprocessor.transform(X_invalid)
