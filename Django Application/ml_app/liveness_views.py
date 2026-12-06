"""
Django views for real-time Face Liveness Detection with randomized challenges.
Kept separate from views.py so existing deepfake detection code remains untouched.
"""

import base64
import json

import cv2
import numpy as np
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST

from .liveness import (
    CHALLENGE_PROMPTS,
    analyze_frame_liveness,
    generate_liveness_challenge,
)


def _reset_session_liveness(request):
    blink_state = {
        "counter_left": 0,
        "counter_right": 0,
        "total_left": 0,
        "total_right": 0,
        "no_face_frames": 0,
        "frames_since_blink": 0,
    }
    challenge_state = generate_liveness_challenge()
    request.session["liveness_blink_state"] = blink_state
    request.session["liveness_challenge_state"] = challenge_state
    return blink_state, challenge_state


def liveness_page(request):
    """Render the real-time Face Liveness Detection page with a fresh challenge."""
    _, challenge_state = _reset_session_liveness(request)
    steps = [
        {"key": step, "label": CHALLENGE_PROMPTS.get(step, step)}
        for step in challenge_state["sequence"]
    ]
    return render(
        request,
        "liveness.html",
        {
            "challenge_steps": steps,
            "first_prompt": steps[0]["label"] if steps else "",
        },
    )


@require_POST
def liveness_analyze_frame(request):
    """
    Analyze a single base64-encoded webcam frame for real-time face liveness,
    EAR blink detection, and randomized challenge progression.
    """
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON payload."}, status=400)

    if payload.get("reset"):
        _, challenge_state = _reset_session_liveness(request)
        seq = challenge_state["sequence"]
        return JsonResponse(
            {
                "reset": True,
                "challenge": {
                    "nonce": challenge_state["nonce"],
                    "sequence": seq,
                    "current_index": 0,
                    "current_challenge": seq[0] if seq else None,
                    "current_prompt": CHALLENGE_PROMPTS.get(seq[0], "") if seq else "",
                    "completed_steps": [],
                    "all_completed": False,
                    "prompts": CHALLENGE_PROMPTS,
                },
            }
        )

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

    blink_state = request.session.get("liveness_blink_state")
    challenge_state = request.session.get("liveness_challenge_state")

    result = analyze_frame_liveness(
        frame_bgr,
        blink_state=blink_state,
        challenge_state=challenge_state,
    )
    request.session["liveness_blink_state"] = result.pop("blink_state")
    request.session["liveness_challenge_state"] = result.pop("challenge_state")
    return JsonResponse(result)
