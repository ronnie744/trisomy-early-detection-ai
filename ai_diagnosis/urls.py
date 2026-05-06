from django.urls import path
from . import views

app_name = 'ai_diagnosis'

urlpatterns = [
    # Main dashboard page
    path('', views.diagnosis_dashboard, name='diagnosis_dashboard'),
    
    # API endpoints
    path('api/analyze/', views.analyze_image, name='analyze_image'),
    path('api/info/', views.pipeline_info, name='pipeline_info'),
    path('api/health/', views.health_check, name='health_check'),
]
