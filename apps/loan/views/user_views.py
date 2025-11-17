# apps/loan/views/user_views.py
from functools import wraps # 이 부분을 파일 상단에 추가해야 합니다.
from flask import render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user
from sqlalchemy.exc import IntegrityError
from datetime import datetime
import uuid
import pandas as pd
from .. import loan # __init__.py에서 정의한 'loan' Blueprint를 임포트
from ..dbmodels import CustInfo, FamilyInfo, LoanApplicantInfo, LoanResult
from ..forms import CustInfoForm, LoanApplyForm
from apps.extensions import db
from apps.dbmodels import User
from apps.decorators import user_required

# 사용자 역할 확인 유틸리티 (User 모델에 is_user() 메서드가 있다고 가정)
def role_required(role_name):
    def decorator(func):
        # functools.wraps를 사용하여 래퍼 함수가 원본 함수의 메타데이터(이름, 모듈, 독스트링 등)를 상속받게 합니다.
        @wraps(func) # <--- 이 데코레이터를 추가합니다.
        @login_required
        def wrapper(*args, **kwargs):
            if current_user.user_type != role_name:
                flash("접근 권한이 없습니다.", "danger")
                return redirect(url_for('loan.user_dashboard')) # 기본 대시보드로 리다이렉트
            return func(*args, **kwargs)
        return wrapper
    return decorator

@loan.route('/dashboard', methods=['GET'])
@login_required
@user_required
#@role_required('USER')
def user_dashboard():
    """고객 대시보드: 자신의 정보와 신청 내역 요약"""
    cust_id = current_user.id
    
    # 최근 CustInfo 로드 (가장 최신 base_dt 기준)
    profile = CustInfo.query.filter_by(cust_id=cust_id).order_by(CustInfo.base_dt.desc()).first()
    
    # 신청 내역 및 예측 결과 로드
    applications = LoanApplicantInfo.query.filter_by(cust_id=cust_id).order_by(LoanApplicantInfo.applicant_date.desc()).all()
    
    # 신청 건별 예측 결과 매핑
    results = {}
    for app in applications:
        result = LoanResult.query.filter_by(applicant_id=app.applicant_id).first()
        results[app.applicant_id] = result.predicted_class if result else '예측 미실행'
        
    return render_template('loan/user/dashboard.html', 
                           profile=profile, 
                           applications=applications,
                           results=results)

@loan.route('/profile/edit', methods=['GET', 'POST'])
@login_required
@user_required
#@role_required('USER')
def profile_edit():
    """고객 기본 정보 (CustInfo, FamilyInfo) 생성 및 수정"""
    form = CustInfoForm()
    cust_id = current_user.id
    current_date = datetime.now().date()
    
    # 기존 정보 로드
    latest_profile = CustInfo.query.filter_by(cust_id=cust_id).order_by(CustInfo.base_dt.desc()).first()
    family_members = FamilyInfo.query.filter_by(cust_id=cust_id, base_dt=latest_profile.base_dt).all() if latest_profile else []

    if form.validate_on_submit():
        try:
            # 1. CustInfo 업데이트 (새로운 base_dt로 생성)
            new_profile = CustInfo(
                base_dt=current_date,
                cust_id=cust_id,
                gender=form.gender.data,
                married=form.married.data,
                education=form.education.data,
                self_employed=form.self_employed.data
            )
            db.session.add(new_profile)
            
            # 2. FamilyInfo도 함께 업데이트 (예시로 간단히 처리)
            # NOTE: 실제 환경에서는 FamilyInfoForm을 별도로 만들어 복잡한 ListField 처리 필요
            # 여기서는 편의상 DB에 있던 FamilyInfo는 다음 버전에서 다시 입력받는 것으로 가정하거나
            # 현재 코드에서 FamilyInfo 처리를 생략하고 CustInfo만 업데이트.
            
            db.session.commit()
            flash("프로필 정보가 성공적으로 업데이트되었습니다.", "success")
            return redirect(url_for('loan.user_dashboard'))
        except IntegrityError:
            db.session.rollback()
            flash("프로필 정보 업데이트 중 오류가 발생했습니다. (Integrity Error)", "danger")
        except Exception as e:
            db.session.rollback()
            flash(f"알 수 없는 오류가 발생했습니다: {e}", "danger")
    
    elif request.method == 'GET' and latest_profile:
        # 폼에 기존 데이터 채우기
        form.gender.data = latest_profile.gender
        form.married.data = latest_profile.married
        form.education.data = latest_profile.education
        form.self_employed.data = latest_profile.self_employed
        
    return render_template('loan/user/profile_edit.html', form=form, family_members=family_members)

@loan.route('/apply', methods=['GET', 'POST'])
@login_required
@user_required
#@role_required('USER')
def loan_apply():
    """대출 신청 (LoanApplicantInfo) 생성"""
    form = LoanApplyForm()
    
    if form.validate_on_submit():
        try:
            # 신청 ID 생성 (간단한 UUID 기반)
            new_applicant_id = 'A-' + str(uuid.uuid4())[:8].upper()
            
            new_application = LoanApplicantInfo(
                applicant_id=new_applicant_id,
                cust_id=current_user.id,
                applicant_income=form.applicant_income.data,
                coapplicant_income=form.coapplicant_income.data,
                loan_amount=form.loan_amount.data,
                loan_amount_term=form.loan_amount_term.data,
                credit_history=form.credit_history.data,
                property_area=form.property_area.data,
                loan_status='심사대기'
            )
            db.session.add(new_application)
            db.session.commit()
            
            # NOTE: 여기서 예측 API (api_views.predict)를 비동기적으로 호출하여 LoanResult를 생성해야 함.
            # 지금은 DB에 저장 후, Expert가 확인하도록 처리.
            
            flash("대출 신청이 성공적으로 접수되었습니다. 심사를 기다려주세요.", "success")
            return redirect(url_for('loan.user_dashboard'))
        except Exception as e:
            db.session.rollback()
            flash(f"대출 신청 중 오류가 발생했습니다: {e}", "danger")
            
    return render_template('loan/user/loan_apply.html', form=form)
