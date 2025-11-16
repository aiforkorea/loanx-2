# apps/loan/ml/model_registry.py

import os
import json
from datetime import datetime
from apps.loan.config.settings import ACTIVE_MODEL_VERSION_FILE

# 실험 기록 저장을 위한 파일 (실제 운영에서는 DB 테이블 사용 권장)
EXPERIMENT_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiment_log.json')

def get_active_model_version() -> str:
    """
    현재 프로덕션에 배포된 모델 버전을 읽어옵니다.
    """
    if os.path.exists(ACTIVE_MODEL_VERSION_FILE):
        with open(ACTIVE_MODEL_VERSION_FILE, 'r') as f:
            return f.read().strip()
    return "v_default_placeholder" # 기본값

def set_active_model_version(version_tag: str) -> bool:
    """
    새로운 모델 버전을 프로덕션으로 활성화하고 파일에 기록합니다.
    (이것이 CI/CD 파이프라인의 'Continuous Deployment' 단계에 해당)
    """
    try:
        with open(ACTIVE_MODEL_VERSION_FILE, 'w') as f:
            f.write(version_tag)
        print(f"프로덕션 모델 버전이 {version_tag}로 설정되었습니다.")
        return True
    except Exception as e:
        print(f"모델 버전 설정 오류: {e}")
        return False

def update_experiment_log(**kwargs):
    """
    모델 학습 결과를 실험 로그 파일에 기록합니다. (메타데이터 추적)
    """
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        **kwargs,
        'duration_seconds': (kwargs.get('end_time') - kwargs.get('start_time')).total_seconds() if 'end_time' in kwargs and 'start_time' in kwargs else None,
        'start_time': kwargs.get('start_time', datetime.now()).isoformat(),
        'end_time': kwargs.get('end_time', datetime.now()).isoformat(),
    }
    
    # 시간 객체는 JSON 직렬화 전에 문자열로 변환
    if 'start_time' in log_entry: del log_entry['start_time']
    if 'end_time' in log_entry: del log_entry['end_time']
    
    if os.path.exists(EXPERIMENT_LOG_PATH):
        with open(EXPERIMENT_LOG_PATH, 'r') as f:
            data = json.load(f)
    else:
        data = []
        
    data.append(log_entry)
    
    with open(EXPERIMENT_LOG_PATH, 'w') as f:
        json.dump(data, f, indent=4)
    
    print(f"실험 로그가 {EXPERIMENT_LOG_PATH}에 기록되었습니다.")

def get_experiment_logs():
    """실험 로그 전체를 로드합니다."""
    if os.path.exists(EXPERIMENT_LOG_PATH):
        with open(EXPERIMENT_LOG_PATH, 'r') as f:
            return json.load(f)
    return []
