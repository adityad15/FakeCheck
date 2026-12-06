"""
Django views for real-time Face Liveness Detection.
Kept separate from views.py so existing deepfake detection code remains untouched.
"""

import base64
import json

import cv2
import numpy as np
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST

from .liveness import analyze_frame_liveness


def liveness_page(request):
    """Render the real-time Face Liveness Detection page and reset blink state."""
    request.session["liveness_blink_state"] = {
        "counter_left": 0,
        "counter_right": 0,
        "total_left": 0,
        "total_right": 0,
    }
    return render(request, "liveness.html")


@require_POST
def liveness_analyze_frame(request):
    """
    Analyze a single base64-encoded webcam frame for real-time face liveness
    and EAR blink detection.
    """
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    if payload.get("reset"):
        request.session["liveness_blink_state"] = {
            "counter_left": 0,
            "counter_right": 0,
            "total_left": 0,
            "total_right": 0,
        }
        return JsonResponse({"reset": True})

    image_data = payload.get("image", "")
    if not image_data:
        return JsonResponse({"error": "Missing image frame."}, status=400)

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return JsonResponse({"error": "Could not decode image frame."}, status=400)

    if frame_bgr is None:
        return JsonResponse({"error": "Invalid image data."}, status=400)

    blink_state = request.session.get("liveness_blink_state") or {
        "counter_left": 0,
        "counter_right": 0,
        "total_left": 0,
        "total_right": 0,
    }

    result = analyze_frame_liveness(frame_bgr, blink_state=blink_state)
    request.session["liveness_blink_state"] = result.pop("blink_state")
    return JsonResponse(result)
