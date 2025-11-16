# apps/loan/ml/preprocessor.py

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# 사용자 정의 변환기 (family_dependents '3+' 처리)
class FamilyDependentsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        # family_dependents 필드의 값을 숫자로 변환합니다.
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X['family_dependents'] = X['family_dependents'].replace('3+', 3).astype(int)
        return X

# 전처리 파이프라인을 정의합니다.
def create_preprocessing_pipeline():
    """
    머신러닝 모델 학습 및 예측에 사용할 전처리 파이프라인을 생성합니다.
    """
    # 1. 수치형 특징 (Numerical Features)
    numeric_features = [
        'applicant_income', 
        'coapplicant_income', 
        'loan_amount', 
        'loan_amount_term'
    ]
    numeric_transformer = Pipeline(steps=[
        # StandardScaler를 사용하여 데이터를 표준화합니다.
        ('scaler', StandardScaler())
    ])

    # 2. 범주형 특징 (Categorical Features)
    # family_dependents를 포함하여 처리하기 위해 먼저 사용자 정의 변환기를 적용합니다.
    categorical_features = [
        'gender', 
        'married', 
        'education', 
        'self_employed', 
        'property_area'
    ]
    categorical_transformer = Pipeline(steps=[
        # OneHotEncoder를 사용하여 범주형 데이터를 숫자로 변환합니다.
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # 3. 복합 처리기 (ColumnTransformer)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('pass', 'passthrough', ['credit_history']) # credit_history는 그대로 사용
        ],
        remainder='drop' # 정의되지 않은 컬럼은 제거
    )

    # 4. 전체 파이프라인
    full_pipeline = Pipeline(steps=[
        ('family_transform', FamilyDependentsTransformer()), # '3+' 처리
        ('preprocessor', preprocessor)
    ])
    
    return full_pipeline

def preprocess_data(df: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    """
    주어진 DataFrame에 전처리 파이프라인을 적용합니다.
    
    Args:
        df (pd.DataFrame): 전처리할 입력 데이터.
        pipeline (Pipeline): fit 또는 transform된 전처리 파이프라인.
        
    Returns:
        pd.DataFrame: 전처리된 데이터.
    """
    return pipeline.transform(df)
