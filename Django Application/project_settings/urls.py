from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from django.http import HttpResponse

def chrome_devtools(request):
    return HttpResponse("{}", content_type="application/json")

urlpatterns = [
    path('.well-known/appspecific/com.chrome.devtools.json', chrome_devtools),
    path('admin/', admin.site.urls),
    path('', include('ml_app.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

