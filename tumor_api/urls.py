from django.contrib import admin
from django.urls import path
from core.views import PredictTumorView, home  # <-- 1. Importa 'home'

urlpatterns = [
    path('admin/', admin.site.urls),
    
    # Ruta de la API (ya la tenemos)
    path('api/predict/', PredictTumorView.as_view(), name='predict-tumor'),
    
    # 2. Ruta del Frontend (la página principal)
    path('', home, name='home'),
]