# apps/loan/monitoring/logging_setup.py

import logging
import logging.handlers
import os

# 로그 파일이 저장될 기본 디렉토리 (프로젝트 루트의 'logs' 폴더 가정)
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'logs')
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

# 로그 파일 경로 정의
MONITOR_LOG_PATH = os.path.join(LOG_DIR, 'mlops_monitor.log')
OPERATIONAL_LOG_PATH = os.path.join(LOG_DIR, 'mlops_operational.log')
REQUEST_LOG_PATH = os.path.join(LOG_DIR, 'mlops_api_requests.log')


def setup_logger(name: str, log_file: str, level=logging.INFO):
    """
    로거 인스턴스를 설정하고 파일 핸들러와 포맷터를 연결합니다.
    """
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s'
    )
    handler = logging.handlers.RotatingFileHandler(
        log_file, 
        maxBytes=10*1024*1024, # 10MB
        backupCount=5,
        encoding='utf-8'
    )
    handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 중복 핸들러 방지
    if not logger.handlers:
        logger.addHandler(handler)
        # 콘솔 출력도 추가 (개발/디버깅 용이성)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
    return logger

# =================================================================
# 공개 로거 함수
# =================================================================

def get_monitor_logger():
    """모델 성능 및 데이터 드리프트 감시 로직에 사용되는 로거"""
    return setup_logger('performance_drift_monitor', MONITOR_LOG_PATH, logging.INFO)

def get_operational_logger():
    """모델 학습, 배포, 시스템 이벤트 등 운영 이벤트에 사용되는 로거"""
    return setup_logger('mlops_operational', OPERATIONAL_LOG_PATH, logging.INFO)

def get_request_logger():
    """API 요청/응답 및 실시간 예측에 대한 로거 (서비스 메트릭)"""
    return setup_logger('api_request_logger', REQUEST_LOG_PATH, logging.INFO)

# Flask 애플리케이션 시작 시 모든 로거 초기화 (선택적)
# def initialize_all_loggers(app):
#     get_monitor_logger()
#     get_operational_logger()
#     get_request_logger()
