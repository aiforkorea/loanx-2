# apps/loan/__init__.py

from flask import Blueprint

# 1. Blueprint 객체 'loan' 정의를 파일 최상단에 위치시킵니다.
#    (이것이 Blueprint 객체를 생성하고 'loan' 변수에 할당하는 역할을 합니다.)
loan = Blueprint('loan', __name__, template_folder='templates') 

# 2. 'loan' 객체가 완전히 정의된 후에 뷰 모듈들을 임포트합니다.
#    (user_views.py 등에서 '@loan.route'를 사용할 수 있도록 이 코드는 반드시 아래에 와야 합니다.)
from .views import user_views, expert_views, mlops_views, api_views