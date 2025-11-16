# === 1. 빌드 단계: 필요한 도구를 갖춘 경량 Python 이미지 사용 ===
# 프로덕션 환경에 적합한 공식 Python 이미지를 사용합니다.
FROM python:3.11-slim as builder

# 환경 변수 설정
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV APP_HOME=/usr/src/app

# 애플리케이션 디렉토리 설정
WORKDIR $APP_HOME

# 종속성 파일을 복사하고 설치
COPY apps/requirements.txt .
RUN pip install --upgrade pip
# production 환경에 필요한 라이브러리만 설치
RUN pip install --no-cache-dir -r requirements.txt

# === 2. 최종 이미지 단계: 최소한의 런타임 환경 구성 ===
FROM python:3.11-slim

# 환경 변수 재설정
ENV APP_HOME=/usr/src/app
WORKDIR $APP_HOME

# 빌드 단계에서 설치된 패키지를 복사
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# 애플리케이션 소스 코드를 복사합니다.
# NOTE: '.dockerignore' 파일에 의해 불필요한 파일은 제외됩니다.
COPY . $APP_HOME

# Flask 애플리케이션을 실행하기 위한 명령어 정의
# Gunicorn을 사용하여 Flask 앱의 Application Factory를 실행합니다.
# worker 수는 CPU 코어 수 * 2 + 1 을 고려하여 설정 (예시: 4개)
CMD ["gunicorn", "--workers", "4", "--bind", "0.0.0.0:8000", "wsgi:application"]
