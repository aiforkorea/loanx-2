# apps/loan/tests/test_preprocessor.py

import pytest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from apps.loan.tests import sample_train_data, preprocessor_pipeline

def test_preprocessor_is_pipeline(preprocessor_pipeline):
    """생성된 객체가 scikit-learn Pipeline 인스턴스인지 확인."""
    assert isinstance(preprocessor_pipeline, Pipeline)

def test_family_dependents_transformation(sample_train_data, preprocessor_pipeline):
    """
    사용자 정의 FamilyDependentsTransformer가 '3+'을 숫자 3으로 정확히 변환하는지 테스트.
    """
    # Pipeline에서 FamilyDependentsTransformer만 추출하여 테스트
    transformer = preprocessor_pipeline.named_steps['family_transform']
    
    temp_df = sample_train_data.copy()
    transformed_df = transformer.transform(temp_df)
    
    # '3+'이 3으로 변환되었는지 확인
    assert (transformed_df['family_dependents'] == 3).any()
    # 모든 값이 정수형으로 변환되었는지 확인
    assert transformed_df['family_dependents'].dtype == np.int64
    
def test_processed_output_shape(sample_train_data, preprocessor_pipeline):
    """
    전처리된 출력 데이터의 행 수가 입력 데이터의 행 수와 일치하는지 확인.
    """
    X = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id'])
    
    # fit 및 transform
    preprocessor_pipeline.fit(X)
    X_processed = preprocessor_pipeline.transform(X)
    
    # 행 수는 동일해야 함
    assert X_processed.shape[0] == X.shape[0]
    
    # 예상 컬럼 개수 확인 (수치 4 + 범주 인코딩된 컬럼 + credit_history 1)
    # 카테고리 (gender:2, married:2, education:2, self_employed:2, property_area:3) -> 총 11개
    # 수치 4개 + credit_history 1개 = 5개
    # 총 예상 컬럼: 5 + 11 = 16개 (정확한 OHE 출력 개수는 데이터에 따라 다름)
    
    # 여기서는 변환 후 최소한 일정 수 이상의 특징이 생성되었는지 확인
    assert X_processed.shape[1] >= 10
    
def test_standardscaler_applied(sample_train_data, preprocessor_pipeline):
    """
    주요 수치형 특징에 대해 StandardScaler가 적용되어 평균이 0에 가깝고 표준편차가 1에 가까운지 확인.
    """
    X = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id'])
    preprocessor_pipeline.fit(X)
    
    # 전처리기 객체 내부의 ColumnTransformer에서 수치형 변환 결과를 추출
    col_transformer = preprocessor_pipeline.named_steps['preprocessor']
    
    # 수치형 컬럼의 인덱스를 찾기 (첫 번째 변환기)
    num_indices = np.where(col_transformer.get_feature_names_out().astype(str).str.startswith('num__'))[0]
    
    X_processed = preprocessor_pipeline.transform(X)
    
    # 표준화된 특징들의 평균과 표준편차 확인
    if num_indices.size > 0:
        num_features_processed = X_processed[:, num_indices]
        
        # 평균이 0에 매우 가까운지 (tol=1e-10)
        assert np.allclose(num_features_processed.mean(axis=0), 0, atol=1e-10)
        # 표준편차가 1에 매우 가까운지 (tol=1e-5)
        assert np.allclose(num_features_processed.std(axis=0), 1, atol=1e-5)
