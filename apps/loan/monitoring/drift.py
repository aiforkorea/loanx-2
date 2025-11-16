# apps/loan/monitoring/drift.py

import pandas as pd
import numpy as np
import scipy.stats as stats
import yaml
import os
from datetime import datetime, timedelta
from apps.extensions import db
from apps.loan.dbmodels import LoanApplicantInfo, IneligibleLoanModelFeaturesTarget
from apps.loan.config.settings import DRIFT_THRESHOLD_P_VALUE
from apps.loan.config.settings import DATA_SCHEMA_PATH
import logging

try:
    from .logging_setup import get_monitor_logger
    monitor_logger = get_monitor_logger()
except ImportError:
    monitor_logger = logging.getLogger('drift_monitor')
    monitor_logger.setLevel(logging.INFO)


def load_schema(path=DATA_SCHEMA_PATH):
    """YAML 파일로부터 데이터 스키마를 로드합니다."""
    if not os.path.exists(path):
        monitor_logger.error(f"스키마 파일 찾을 수 없음: {path}")
        return None
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def fetch_reference_and_current_data(days_ago=30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    참조 데이터(학습 데이터셋)와 현재 운영 데이터를 로드합니다.
    """
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days_ago)

    monitor_logger.info("--- 드리프트 참조 데이터 로드 (IneligibleLoanModelFeaturesTarget) ---")
    # 참조 데이터: 전체 학습 데이터셋을 로드 (혹은 특정 버전만)
    ref_df = pd.read_sql(db.session.query(IneligibleLoanModelFeaturesTarget).statement, db.session.bind)
    ref_df = ref_df.drop(columns=['base_ym', 'applicant_id', 'loan_status'])

    monitor_logger.info(f"--- 드리프트 운영 데이터 로드 ({start_date} ~ {end_date}) ---")
    # 운영 데이터: 최근 N일간의 LoanApplicantInfo (cust_id는 제외)
    query = db.session.query(
        LoanApplicantInfo.applicant_income,
        LoanApplicantInfo.coapplicant_income,
        LoanApplicantInfo.loan_amount,
        LoanApplicantInfo.loan_amount_term,
        LoanApplicantInfo.credit_history,
        LoanApplicantInfo.property_area,
        LoanApplicantInfo.applicant_date # 날짜 필터링에만 사용
    ).filter(
        LoanApplicantInfo.applicant_date.between(start_date, end_date)
    )
    current_df = pd.read_sql(query.statement, db.session.bind)
    current_df = current_df.drop(columns=['applicant_date'])
    
    # NOTE: LoanApplicantInfo에는 CustInfo의 성별/교육수준 정보가 없으므로, 
    # MLOps 관점에서 Drift 감지를 위해 해당 정보를 JOIN하여 사용해야 하지만, 
    # 여기서는 dbmodels.py에 있는 공통 필드만 사용합니다.
    
    monitor_logger.info(f"참조 데이터 크기: {len(ref_df)}, 운영 데이터 크기: {len(current_df)}")
    return ref_df, current_df

def check_categorical_drift(ref_series: pd.Series, current_series: pd.Series, feature_name: str) -> dict:
    """카테고리형 특징의 드리프트를 Chi-Square 테스트로 확인합니다."""
    
    # 두 데이터셋의 빈도표 (Contingency Table) 생성
    ref_counts = ref_series.value_counts().rename('Reference')
    curr_counts = current_series.value_counts().rename('Current')
    
    # 외부 조인하여 두 데이터셋에 모두 있는 카테고리만 사용
    combined_counts = pd.concat([ref_counts, curr_counts], axis=1).fillna(1) # 0이면 Chi2 오류, 1로 대체
    
    # Chi-Square Test 실행 (귀무가설: 두 분포는 같다)
    chi2, p_value, _, _ = stats.chi2_contingency(combined_counts.values)
    
    return {
        'feature': feature_name,
        'test': 'Chi-Square',
        'p_value': p_value,
        'drift_detected': p_value < DRIFT_THRESHOLD_P_VALUE
    }

def check_numerical_drift(ref_series: pd.Series, current_series: pd.Series, feature_name: str) -> dict:
    """수치형 특징의 드리프트를 Kolmogorov-Smirnov 테스트로 확인합니다."""
    
    # K-S Test 실행 (귀무가설: 두 분포는 같다)
    ks_stat, p_value = stats.ks_2samp(ref_series.dropna(), current_series.dropna())

    return {
        'feature': feature_name,
        'test': 'Kolmogorov-Smirnov',
        'p_value': p_value,
        'drift_detected': p_value < DRIFT_THRESHOLD_P_VALUE
    }

def monitor_data_drift():
    """
    데이터 드리프트를 감지하고 경고를 발생시킵니다.
    """
    ref_df, current_df = fetch_reference_and_current_data()
    schema = load_schema()
    drift_results = []
    
    if current_df.empty or schema is None:
        monitor_logger.warning("데이터 또는 스키마가 부족하여 드리프트 모니터링을 건너뜁니다.")
        return []

    # 1. 카테고리 특징 드리프트 검사
    for feature in schema['features']['categorical']:
        col = feature['name']
        if col in ref_df.columns and col in current_df.columns:
            result = check_categorical_drift(ref_df[col].astype(str), current_df[col].astype(str), col)
            drift_results.append(result)
            if result['drift_detected']:
                monitor_logger.warning(f"🚨 드리프트 경고 (Categorical): {col} (p-value: {result['p_value']:.4f})")

    # 2. 수치 특징 드리프트 검사
    for feature in schema['features']['numerical']:
        col = feature['name']
        if col in ref_df.columns and col in current_df.columns:
            result = check_numerical_drift(ref_df[col], current_df[col], col)
            drift_results.append(result)
            if result['drift_detected']:
                monitor_logger.warning(f"🚨 드리프트 경고 (Numerical): {col} (p-value: {result['p_value']:.4f})")
                
    monitor_logger.info(f"총 {len(drift_results)}개의 특징에 대해 드리프트 검사 완료.")
    return drift_results

if __name__ == '__main__':
    # monitor_data_drift()
    pass
