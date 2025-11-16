# apps/loan/dbmodels.py
from apps.extensions import db
from sqlalchemy import BigInteger, DECIMAL, PrimaryKeyConstraint, ForeignKeyConstraint, ForeignKey, Date, String, Text
from sqlalchemy.orm import relationship
from datetime import datetime

# apps/dbmodels.py에서 User, PredictionResult 모델을 참조
# UserMixin, generate_password_hash 등은 apps/dbmodels.py에 있다고 가정하고 가져오지 않음
# Enum, func 등은 apps/dbmodels.py에서 이미 import 되어 있다고 가정
from apps.dbmodels import User, PredictionResult 
 
# --- 1. CustInfo 모델 (고객 기본 정보) ---
class CustInfo(db.Model):
    __tablename__ = 'cust_info'
    base_dt = db.Column(Date, primary_key=True, default=datetime.now().date()) 
    cust_id = db.Column(db.Integer, ForeignKey('users.id'), primary_key=True)
    
    gender = db.Column(db.String(10), nullable=True)
    married = db.Column(db.String(5), nullable=True)
    education = db.Column(db.String(20), nullable=True)
    self_employed = db.Column(db.String(5), nullable=True)
    
    # 관계 설정
    user = relationship('User', backref='customer_info', uselist=False)
    family_members = relationship('FamilyInfo', back_populates='parent_cust', lazy='dynamic')
    
    def __repr__(self):
        return f"<CustInfo {self.base_dt}/{self.cust_id}>"
 
# --- 2. FamilyInfo 모델 (가족 정보) ---
class FamilyInfo(db.Model):
    __tablename__ = 'family_info'
    
    base_dt = db.Column(Date, primary_key=True, default=datetime.now().date())
    cust_id = db.Column(db.Integer, primary_key=True)
    family_cust_id = db.Column(db.String(10), primary_key=True) # 가족 구성원 ID (Unique within cust_id)
    
    living_together = db.Column(db.String(5), nullable=True)
    
    # Foreign Key Constraint (CustInfo와의 복합키 참조)
    __table_args__ = (
        ForeignKeyConstraint(
            ['base_dt', 'cust_id'], 
            ['cust_info.base_dt', 'cust_info.cust_id']
        ),
        PrimaryKeyConstraint('base_dt', 'cust_id', 'family_cust_id')
    )
    parent_cust = relationship('CustInfo', back_populates='family_members')
    
    def __repr__(self):
        return f"<FamilyInfo {self.base_dt}/{self.cust_id}/{self.family_cust_id}>"
 
# --- 3. LoanDefaultAccount 모델 (연체 계좌 정보) ---
class LoanDefaultAccount(db.Model):
    __tablename__ = 'loan_default_account'
    
    loan_account_id = db.Column(db.String(12), primary_key=True)
    
    registration_date = db.Column(Date, nullable=True) 
    registration_time = db.Column(db.String(6), nullable=True)
    loan_default = db.Column(db.String(5), nullable=True)
    
    loan_applicants = relationship('LoanApplicantInfo', back_populates='loan_account', lazy='dynamic')
    
    def __repr__(self):
        return f"<LoanDefaultAccount {self.loan_account_id}>"
 
# --- 4. LoanApplicantInfo 모델 (대출 신청 정보) ---
class LoanApplicantInfo(db.Model):
    __tablename__ = 'loan_applicant_info'
    
    applicant_id = db.Column(db.String(10), primary_key=True)
    
    applicant_date = db.Column(Date, nullable=False, default=datetime.now().date()) 
    applicant_time = db.Column(db.String(6), nullable=False, default=datetime.now().strftime('%H%M%S'))
    
    cust_id = db.Column(db.Integer, ForeignKey('users.id'), nullable=False)
    
    applicant_income = db.Column(BigInteger, nullable=True)
    coapplicant_income = db.Column(BigInteger, nullable=True)
    credit_history = db.Column(DECIMAL(5, 2), nullable=True)
    property_area = db.Column(db.String(10), nullable=True)
    loan_amount = db.Column(BigInteger, nullable=True)
    loan_amount_term = db.Column(db.Integer, nullable=True)
    
    # 심사 상태 (Expert가 U하는 핵심 필드)
    loan_status = db.Column(db.String(20), default='심사대기', nullable=False) # '심사대기', '심사중', '승인', '거절'
    
    # FK: LoanDefaultAccount 참조
    loan_account_id = db.Column(db.String(12), ForeignKey('loan_default_account.loan_account_id'), nullable=True)
    
    # 관계 설정
    applicant_user = relationship('User', backref='loan_applications', lazy=True)
    loan_account = relationship('LoanDefaultAccount', back_populates='loan_applicants')
    
    def __repr__(self):
        return f"<LoanApplicantInfo {self.applicant_id}>"
 
# --- 5. LoanResult 모델 (PredictionResult 상속) ---
class LoanResult(PredictionResult):
    """
    PredictionResult 모델을 상속받아 대출 예측 결과를 저장합니다. (Single Table Inheritance)
    """
    
    # 부모 PredictionResult의 PK를 참조하는 Secondary Foreign Key이자 PK
    id = db.Column(db.Integer, ForeignKey('prediction_results.id'), primary_key=True)
    
    # 대출 예측 결과에 특화된 필드 추가
    applicant_id = db.Column(db.String(10), ForeignKey('loan_applicant_info.applicant_id'), nullable=True, index=True, comment="대출 신청 ID")
    
    # 예측 시 사용된 주요 입력값 (XAI/추적성 확보)
    loan_amount = db.Column(db.BigInteger, nullable=True, comment="신청 대출 금액")
    applicant_income = db.Column(db.BigInteger, nullable=True, comment="신청인 수입액")
    
    # XAI 점수 저장을 위한 필드 추가 (explainer.py와 연동)
    xai_scores = db.Column(db.Text, nullable=True, comment="예측에 기여한 특징 점수 (JSON/Text)")

    # STI 설정을 통해 부모 모델에 이 자식 모델의 정체를 등록합니다.
    __mapper_args__ = {
        'polymorphic_identity': 'loan_prediction' 
    }
    
    # 관계 설정
    loan_application = relationship('LoanApplicantInfo', backref='loan_prediction_result', uselist=False)
    
    def __repr__(self) -> str:
        return (
            f"<LoanResult("
            f"user_id={self.user_id}, "
            f"predicted_class='{self.predicted_class}', "
            f"applicant_id='{self.applicant_id}'"
            f")>"
        )
 
# --- 6. IneligibleLoanModelFeaturesTarget 모델 (특징 및 목표 변수) ---
class IneligibleLoanModelFeaturesTarget(db.Model):
    __tablename__ = 'ineligible_loan_model_features_target'
    
    base_ym = db.Column(db.String(8), nullable=False) # 기준 연월
    applicant_id = db.Column(db.String(10), nullable=False)  # 신청 ID (Primary Key의 일부)
    
    gender = db.Column(db.String(10))
    married = db.Column(db.String(5))
    family_dependents = db.Column(db.String(21)) 
    education = db.Column(db.String(20))
    self_employed = db.Column(db.String(5))
    applicant_income = db.Column(db.BigInteger)
    coapplicant_income = db.Column(db.BigInteger)
    loan_amount_term = db.Column(db.Integer)
    credit_history = db.Column(db.Numeric(5, 2))
    property_area = db.Column(db.String(10))
    loan_status = db.Column(db.String(12))  # 대출상태 구분(정답지 - Target)
    
    # 복합 기본 키 설정
    __table_args__ = (
        PrimaryKeyConstraint('base_ym', 'applicant_id', name='pk_loan_features_target'),
    )
    
    def __repr__(self):
        return f"<LoanFeaturesTarget {self.base_ym}/{self.applicant_id}>"
