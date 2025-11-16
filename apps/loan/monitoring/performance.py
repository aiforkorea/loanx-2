# apps/loan/monitoring/performance.py

import pandas as pd
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from apps.extensions import db
from apps.loan.dbmodels import LoanApplicantInfo, LoanResult
from apps.loan.config.settings import PERFORMANCE_THRESHOLD
from sqlalchemy import text
import logging

# 로거 설정 (logging_setup.py에서 가져옴)
try:
    from .logging_setup import get_monitor_logger
    monitor_logger = get_monitor_logger()
except ImportError:
    monitor_logger = logging.getLogger('performance_monitor')
    monitor_logger.setLevel(logging.INFO)


def fetch_evaluation_data(start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    특정 기간 동안의 AI 예측 결과와 실제 전문가 심사 결과를 결합하여 가져옵니다.
    
    Args:
        start_date (datetime): 조회 시작일.
        end_date (datetime): 조회 종료일.
        
    Returns:
        pd.DataFrame: 결합된 평가 데이터셋.
    """
    monitor_logger.info(f"성능 평가 데이터 로드: {start_date.date()} ~ {end_date.date()}")
    
    # SQL 쿼리를 사용하여 PredictionResult(LoanResult)와 LoanApplicantInfo를 조인
    # 조건: 신청일이 기간 내에 있고, 심사 상태가 '승인' 또는 '거절'로 최종 결정된 경우만 포함
    query = db.session.query(
        LoanResult.predicted_class.label('prediction'),
        LoanApplicantInfo.loan_status.label('true_label')
    ).join(
        LoanApplicantInfo, LoanResult.applicant_id == LoanApplicantInfo.applicant_id
    ).filter(
        LoanApplicantInfo.applicant_date.between(start_date.date(), end_date.date()),
        LoanApplicantInfo.loan_status.in_(['승인', '거절'])
    )
    
    df = pd.read_sql(query.statement, db.session.bind)
    
    # 레이블 인코딩 (Y/승인=1, N/거절=0)
    df['prediction_int'] = df['prediction'].apply(lambda x: 1 if x == 'Y' else 0)
    df['true_int'] = df['true_label'].apply(lambda x: 1 if x == '승인' else 0)
    
    monitor_logger.info(f"평가 데이터셋 크기: {len(df)}")
    return df

def calculate_model_metrics(df: pd.DataFrame) -> dict:
    """
    주어진 데이터프레임을 사용하여 모델 성능 지표를 계산합니다.
    """
    if df.empty or len(df) < 50: # 최소 샘플 수 가정
        return {"error": "데이터 부족", "count": len(df)}
    
    try:
        y_true = df['true_int']
        y_pred = df['prediction_int']
        
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        
        metrics = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'sample_count': len(df),
            'timestamp': datetime.now().isoformat()
        }
        return metrics
    except Exception as e:
        monitor_logger.error(f"성능 지표 계산 중 오류 발생: {e}")
        return {"error": str(e)}

def monitor_performance_and_alert():
    """
    최근 30일간의 모델 성능을 모니터링하고 임계값 이하일 경우 경고를 발생시킵니다.
    (이 함수는 Celery/Cron job 등으로 주기적으로 실행됩니다.)
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    with db.session.begin():
        df = fetch_evaluation_data(start_date, end_date)
        metrics = calculate_model_metrics(df)

    if 'error' in metrics:
        monitor_logger.warning(f"성능 모니터링 실패: {metrics['error']}")
        return

    f1 = metrics['f1_macro']
    monitor_logger.info(f"최근 30일 F1 Score: {f1:.4f} (임계값: {PERFORMANCE_THRESHOLD})")

    if f1 < PERFORMANCE_THRESHOLD:
        alert_message = f"🚨 성능 저하 경고! F1 Score가 임계값({PERFORMANCE_THRESHOLD}) 이하인 {f1:.4f}입니다."
        monitor_logger.error(alert_message)
        # TODO: MLOps 대시보드 알림 등록, 이메일/Slack 전송 등의 외부 알림 로직 추가
    else:
        monitor_logger.info("모델 성능 양호.")

    return metrics

if __name__ == '__main__':
    # Flask 앱 컨텍스트 내에서 실행 가정 (예: Flask Shell 또는 Celery Worker)
    # monitor_performance_and_alert()
    pass
