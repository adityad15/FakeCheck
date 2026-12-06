# """project_settings URL Configuration
# """
# from django.contrib import admin
# from django.urls import path, include
# from . import views
# from .views import about, index, predict_page,cuda_full, homepage

# app_name = 'ml_app'
# handler404 = views.handler404

# urlpatterns = [
#     path('', homepage, name='home'),  # Homepage at root '/'
#     path('index/', index, name='index'),  # Use 'index' as the name
#     path('about/', about, name='about'),
#     path('predict/', predict_page, name='predict'),
#     path('cuda_full/', cuda_full, name='cuda_full'),
    
# ]
import os
from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static
from . import views
from .liveness_views import liveness_analyze_frame, liveness_page
from .views import about, index, predict_page, cuda_full, homepage, report_page, logout_view

app_name = 'ml_app'
handler404 = views.handler404

urlpatterns = [
    path('', homepage, name='home'),  
    path('index/', index, name='index'),  
    path('liveness/', liveness_page, name='liveness'),
    path('liveness/analyze-frame/', liveness_analyze_frame, name='liveness_analyze_frame'),
    path('about/', about, name='about'),
    path('predict/', predict_page, name='predict'),
    path('predict/report/', report_page, name='report'),
    path('cuda_full/', cuda_full, name='cuda_full'),
    path('logout/', logout_view, name='logout'),
]

# ✅ Add static file serving during development
if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATICFILES_DIRS[0])
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static('/uploaded_images/', document_root=os.path.join(settings.BASE_DIR, 'uploaded_images'))

