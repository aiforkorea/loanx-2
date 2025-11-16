# apps/loan/tests/test_fairness.py

import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from apps.loan.tests import trained_artifacts, sample_train_data
import joblib

# 공정성 평가를 위한 지표 함수 (Differential Fairness Metrics)
def calculate_disparate_impact(df, protected_attribute, positive_class=1):
    """
    Disparate Impact Ratio (DIR) 계산: 
    Protected Group의 Positive Outcome 비율 / Unprotected Group의 Positive Outcome 비율.
    DIR이 1에 가까울수록 공정합니다. (일반적으로 0.8 <= DIR <= 1.25 허용)
    """
    # 1. 'Male'을 Unprotected Group (참조 그룹)으로 설정
    unprotected = df[df[protected_attribute] == 'Male']
    protected = df[df[protected_attribute] == 'Female']
    
    rate_unprotected = (unprotected['prediction'] == positive_class).mean()
    rate_protected = (protected['prediction'] == positive_class).mean()
    
    if rate_unprotected == 0:
        return np.inf if rate_protected > 0 else 1.0
        
    dir_ratio = rate_protected / rate_unprotected
    return dir_ratio

def calculate_equal_opportunity_difference(df, protected_attribute, positive_class=1):
    """
    Equal Opportunity Difference (EOD) 계산:
    True Positive Rate (TPR) 차이 (Protected TPR - Unprotected TPR).
    EOD가 0에 가까울수록 공정합니다.
    (True Label이 1인 경우에 대한 예측이 공정한지 확인)
    """
    # True Positive Rate (TPR) = Recall = TP / (TP + FN)
    
    # 1. True Label이 Positive (1)인 데이터만 필터링
    df_positive = df[df['true_label'] == positive_class]

    # 2. 그룹 분리
    unprotected = df_positive[df_positive[protected_attribute] == 'Male']
    protected = df_positive[df_positive[protected_attribute] == 'Female']
    
    # 3. TPR 계산: (Positive Prediction / Total Positive True Label)
    if len(unprotected) == 0:
        tpr_unprotected = 0
    else:
        tpr_unprotected = (unprotected['prediction'] == positive_class).sum() / len(unprotected)
        
    if len(protected) == 0:
        tpr_protected = 0
    else:
        tpr_protected = (protected['prediction'] == positive_class).sum() / len(protected)
        
    eod = tpr_protected - tpr_unprotected
    return eod

# 실제 테스트 함수
@pytest.fixture(scope="module")
def predicted_data_for_fairness(trained_artifacts, sample_train_data):
    """학습된 모델로 샘플 데이터에 대한 예측을 수행하고 결과를 반환."""
    model_dir, loaded_model, loaded_preprocessor = trained_artifacts
    
    X = sample_train_data.drop(columns=['loan_status', 'base_ym', 'applicant_id'])
    y = sample_train_data['loan_status'].map({'Y': 1, 'N': 0})
    
    X_processed = loaded_preprocessor.transform(X)
    predictions = loaded_model.predict(X_processed)
    
    # 결과를 원본 데이터에 병합
    df = sample_train_data.copy()
    df['prediction'] = predictions
    df['true_label'] = y
    return df

def test_disparate_impact_on_gender(predicted_data_for_fairness):
    """성별에 따른 Disparate Impact Ratio (DIR) 테스트."""
    df = predicted_data_for_fairness
    dir_ratio = calculate_disparate_impact(df, protected_attribute='gender')
    
    print(f"\n[Fairness Test] Gender DIR: {dir_ratio:.4f}")
    
    # DIR은 0.8 ~ 1.25 사이에 있어야 함을 검증 (엄격한 기준)
    assert 0.8 <= dir_ratio <= 1.25

def test_equal_opportunity_on_gender(predicted_data_for_fairness):
    """성별에 따른 Equal Opportunity Difference (EOD) 테스트."""
    df = predicted_data_for_fairness
    eod = calculate_equal_opportunity_difference(df, protected_attribute='gender')
    
    print(f"[Fairness Test] Gender EOD: {eod:.4f}")
    
    # EOD는 0에 가까워야 함 (절대값이 0.2 이하 허용)
    assert abs(eod) <= 0.2
