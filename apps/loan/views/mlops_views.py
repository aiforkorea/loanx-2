# apps/loan/views/mlops_views.py

from flask import render_template, request, redirect, url_for, flash
from flask_login import login_required
from sqlalchemy import func

from apps.decorators import mlops_required
from .. import loan
from ..dbmodels import IneligibleLoanModelFeaturesTarget, LoanResult
from ..forms import MLDataUploadForm, ModelVersionForm
from apps.extensions import db
from apps.loan.config.settings import PERFORMANCE_THRESHOLD
from apps.loan.ml.training import train_new_model, load_training_data
from apps.loan.ml.model_registry import get_active_model_version, set_active_model_version, get_experiment_logs
from apps.loan.monitoring.performance import monitor_performance_and_alert # 성능 모니터링 로직 호출
from apps.loan.monitoring.drift import monitor_data_drift # 드리프트 모니터링 로직 호출
import pandas as pd
from datetime import datetime
import os
from .user_views import role_required

# NOTE: 이 모듈의 모든 함수는 @role_required('MLOPS') 데코레이터가 필요합니다.

@loan.route('/mlops/dashboard', methods=['GET'])
@login_required
@mlops_required
#@role_required('MLOPS')
def mlops_dashboard():
    """MLOps 대시보드: 모델 상태, 데이터 상태, 모니터링 요약"""
    
    current_version = get_active_model_version()
    
    # 1. 데이터 상태 요약
    data_count = IneligibleLoanModelFeaturesTarget.query.count()
    latest_base_ym = db.session.query(func.max(IneligibleLoanModelFeaturesTarget.base_ym)).scalar()
    
    # 2. 모델 성능 요약 (Monitor 로직에서 최근 값 가져오기)
    # 실제로는 DB 테이블에서 모니터링 결과를 가져와야 하지만, 여기서는 임시 값 사용
    recent_performance = monitor_performance_and_alert() # 성능 모니터링 실행 및 결과 반환
    recent_drift = monitor_data_drift() # 드리프트 모니터링 실행 및 결과 반환
    
    # 3. 실험 로그
    experiment_logs = get_experiment_logs()
    
    return render_template('loan/mlops/dashboard.html', 
                           current_version=current_version,
                           data_count=data_count,
                           latest_base_ym=latest_base_ym,
                           performance=recent_performance,
                           drift_results=recent_drift,
                           experiment_logs=experiment_logs,
                           threshold=PERFORMANCE_THRESHOLD)

@loan.route('/mlops/data/manage', methods=['GET', 'POST'])
@login_required
@mlops_required
#@role_required('MLOPS')
def data_manage():
    """ML 학습 데이터 (IneligibleLoanModelFeaturesTarget) 관리 (C, R, U, D)"""
    upload_form = MLDataUploadForm()
    version_form = ModelVersionForm()
    
    # 데이터 조회 (R)
    data = load_training_data().head(10).to_dict('records') # 샘플 10개만 보여주기
    
    if upload_form.validate_on_submit() and 'data_file' in request.files:
        f = upload_form.data_file.data
        base_ym = upload_form.base_ym.data
        
        try:
            # CSV 파일 읽기
            df = pd.read_csv(f)
            df['base_ym'] = base_ym
            
            # DB에 일괄 저장 (C)
            with db.session.begin():
                for index, row in df.iterrows():
                    # NOTE: 여기서 데이터 유효성 검사 (data_schema.yaml) 로직이 추가되어야 함
                    
                    # dbmodels의 컬럼명과 row의 키를 매핑하여 객체 생성
                    record = IneligibleLoanModelFeaturesTarget(**row.to_dict())
                    db.session.add(record)
            
            flash(f"총 {len(df)}건의 학습 데이터가 성공적으로 업로드되었습니다. (기준월: {base_ym})", "success")
            return redirect(url_for('loan.mlops_dashboard'))
        
        except Exception as e:
            db.session.rollback()
            flash(f"데이터 업로드 및 처리 중 오류 발생: {e}", "danger")

    return render_template('loan/mlops/data_upload.html', 
                           upload_form=upload_form, 
                           version_form=version_form,
                           sample_data=data)

@loan.route('/mlops/model/train', methods=['POST'])
@login_required
@mlops_required
#@role_required('MLOPS')
def model_train():
    """모델 재학습 트리거 (CT)"""
    form = ModelVersionForm()
    if form.validate_on_submit() and form.train_trigger.data:
        version_tag = form.version_tag.data
        
        # NOTE: 실제 환경에서는 Celery/RQ 등의 비동기 큐를 통해 train_new_model을 백그라운드에서 실행해야 함
        
        if train_new_model(version_tag):
            flash(f"모델 학습({version_tag})이 성공적으로 완료되었으며, 아티팩트가 저장되었습니다.", "success")
        else:
            flash("모델 학습에 실패했습니다. 로그를 확인하세요.", "danger")
            
        return redirect(url_for('loan.mlops_dashboard'))
    flash("유효하지 않은 요청입니다.", "danger")
    return redirect(url_for('loan.mlops_dashboard'))

@loan.route('/mlops/model/deploy', methods=['POST'])
@login_required
@mlops_required
#@role_required('MLOPS')
def model_deploy():
    """모델 배포 (CI/CD)"""
    form = ModelVersionForm()
    if form.validate_on_submit() and form.deploy_trigger.data:
        version_tag = form.version_tag.data
        
        # NOTE: 이 로직은 모델 아티팩트가 실제로 존재하는지 확인해야 함
        
        if set_active_model_version(version_tag):
            flash(f"모델 버전 {version_tag}가 프로덕션에 성공적으로 배포(활성화)되었습니다.", "success")
        else:
            flash("모델 버전 활성화에 실패했습니다.", "danger")
            
        return redirect(url_for('loan.mlops_dashboard'))
    flash("유효하지 않은 요청입니다.", "danger")
    return redirect(url_for('loan.mlops_dashboard'))
