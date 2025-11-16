# apps/loan/config/settings.py

import os

# =================================================================
# MLOps 환경 설정
# =================================================================

# 모델 파일이 저장되는 디렉토리 (apps/loan/model/)
MODEL_BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model')

# 프로덕션에서 사용될 모델의 버전 정보 파일 경로
# model_registry.py에서 이 파일을 읽고 현재 활성 모델을 로드합니다.
ACTIVE_MODEL_VERSION_FILE = os.path.join(MODEL_BASE_DIR, 'active_version.txt')

# 데이터 유효성 검사를 위한 스키마 파일 경로
DATA_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ml', 'data_schema.yaml')

# 재학습을 트리거하는 성능 임계값 (모니터링: performance.py와 연동)
# 예: 정확도가 이 값 이하로 떨어지면 경고 발생
PERFORMANCE_THRESHOLD = 0.85

# 데이터 드리프트 감지 임계값 (monitoring: drift.py와 연동)
# 예: 특징 분포 변화 지표가 이 값 이상이면 경고 발생
DRIFT_THRESHOLD_P_VALUE = 0.05

# =================================================================
# 대출 도메인 상수
# =================================================================

# 대출 신청 ID 생성 포맷 (LoanApplicantInfo)
APPLICANT_ID_FORMAT = "A-{year}-{sequence:04d}"

# 대출 심사 상태 목록
LOAN_STATUS_OPTIONS = ['심사대기', '심사중', '승인', '거절']

# 연체 상태
DEFAULT_STATUS_OPTIONS = ['Yes', 'No']
