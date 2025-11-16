# apps/loan/tests/__init__.py

import pytest
import pandas as pd
import numpy as np
import os
import joblib
from apps.loan.ml.preprocessor import create_preprocessing_pipeline
from apps.loan.ml.training import train_new_model
from apps.loan.config.settings import MODEL_BASE_DIR

# 테스트에 사용할 더미 학습 데이터를 생성하는 Fixture
@pytest.fixture(scope="module")
def sample_train_data():
    """
    전처리와 모델 학습에 사용할 더미 학습 데이터프레임을 생성합니다.
    """
    data = {
        'base_ym': ['202401', '202401', '202401', '202402', '202402', '202402'],
        'applicant_id': ['A001', 'A002', 'A003', 'A004', 'A005', 'A006'],
        'gender': ['Male', 'Female', 'Male', 'Male', 'Female', 'Male'],
        'married': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No'],
        'family_dependents': ['0', '1', '3+', '0', '2', '0'],
        'education': ['Graduate', 'Not Graduate', 'Graduate', 'Graduate', 'Not Graduate', 'Graduate'],
        'self_employed': ['No', 'Yes', 'No', 'No', 'Yes', 'No'],
        'applicant_income': [50000000, 35000000, 60000000, 40000000, 70000000, 30000000],
        'coapplicant_income': [10000000, 0, 5000000, 0, 15000000, 0],
        'loan_amount': [12000000, 8000000, 20000000, 10000000, 15000000, 7000000],
        'loan_amount_term': [360, 360, 180, 360, 120, 360],
        'credit_history': [1.00, 0.00, 1.00, 1.00, 0.00, 1.00],
        'property_area': ['Urban', 'Rural', 'Semiurban', 'Urban', 'Rural', 'Semiurban'],
        'loan_status': ['Y', 'N', 'Y', 'Y', 'N', 'Y'] # Target
    }
    return pd.DataFrame(data)

# 전처리 파이프라인 객체를 생성하는 Fixture
@pytest.fixture(scope="module")
def preprocessor_pipeline():
    """전처리 파이프라인 인스턴스를 반환합니다."""
    return create_preprocessing_pipeline()

# 전처리된 데이터를 생성하는 Fixture
@pytest.fixture(scope="module")
def processed_data(sample_train_data, preprocessor_pipeline):
    """더미 데이터로 전처리 파이프라인을 학습시키고 변환된 데이터를 반환합니다."""
    X = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id'])
    preprocessor_pipeline.fit(X)
    X_processed = preprocessor_pipeline.transform(X)
    return X_processed

# 학습된 모델과 전처리기를 아티팩트로 저장하는 Fixture
@pytest.fixture(scope="module")
def trained_artifacts(tmpdir_factory, sample_train_data):
    """
    임시 디렉토리에 모델 및 전처리 아티팩트를 저장하고 경로를 반환합니다.
    (실제 train_new_model 함수가 DB에 의존하므로, 여기서는 테스트용 더미 학습을 수행)
    """
    version_tag = 'v_test_fixture'
    temp_model_dir = tmpdir_factory.mktemp("models")
    save_dir = os.path.join(temp_model_dir, version_tag)
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 학습 및 저장 로직 (training.py에서 간소화)
    from sklearn.linear_model import LogisticRegression
    X = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id'])
    y = sample_train_data['loan_status'].map({'Y': 1, 'N': 0})
    
    preprocessor = create_preprocessing_pipeline()
    X_processed = preprocessor.fit_transform(X)
    
    model = LogisticRegression(random_state=42, solver='liblinear').fit(X_processed, y)
    
    joblib.dump(model, os.path.join(save_dir, 'loan_predictor.pkl'))
    joblib.dump(preprocessor, os.path.join(save_dir, 'preprocessor.pkl'))
    
    return save_dir, model, preprocessor
