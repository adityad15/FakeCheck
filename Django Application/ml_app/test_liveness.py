import base64
import json

import cv2
import numpy as np
import torch
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse

from .liveness import (
    LivenessNet,
    NO_FACE_RESET_FRAMES,
    _heuristic_liveness_score,
    analyze_frame_liveness,
    eye_aspect_ratio,
)


class LivenessArchitectureTests(SimpleTestCase):
    def test_liveness_net_output_shape(self):
        model = LivenessNet(width=32, height=32, depth=3, classes=2)
        model.eval()
        batch = torch.rand(2, 3, 32, 32)
        with torch.inference_mode():
            logits = model(batch)
        self.assertEqual(tuple(logits.shape), (2, 2))

    def test_eye_aspect_ratio_open_vs_closed(self):
        open_eye = np.array(
            [[0, 10], [5, 16], [15, 16], [20, 10], [15, 4], [5, 4]],
            dtype=np.float32,
        )
        closed_eye = np.array(
            [[0, 10], [5, 11], [15, 11], [20, 10], [15, 9], [5, 9]],
            dtype=np.float32,
        )
        self.assertGreater(eye_aspect_ratio(open_eye), 0.5)
        self.assertLess(eye_aspect_ratio(closed_eye), 0.2)

    def test_analyze_frame_no_face_returns_expected_structure(self):
        blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = analyze_frame_liveness(blank_frame)
        self.assertFalse(result["face_detected"])
        self.assertEqual(result["label"], "NO FACE")
        self.assertEqual(result["total_blinks"], 0)
        self.assertIn("blink_state", result)

    def test_glare_and_moire_screen_scores_as_spoof(self):
        # Synthetic phone-screen ROI: periodic pixel-grid + specular glare patch
        screen = np.full((128, 128, 3), 120, dtype=np.uint8)
        screen[::2, ::2] = 220
        screen[10:50, 10:50] = 255
        self.assertLess(_heuristic_liveness_score(screen), 0.5)

    def test_blink_state_resets_after_consecutive_no_face_frames(self):
        blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        state = {
            "counter_left": 0,
            "counter_right": 0,
            "total_left": 2,
            "total_right": 2,
            "no_face_frames": 0,
            "frames_since_blink": 0,
        }
        for _ in range(NO_FACE_RESET_FRAMES):
            result = analyze_frame_liveness(blank_frame, blink_state=state)
            state = result["blink_state"]
        self.assertEqual(result["total_blinks"], 0)


class LivenessEndpointsTests(TestCase):
    def setUp(self):
        self.client = Client()

    def test_liveness_page_renders(self):
        response = self.client.get(reverse("ml_app:liveness"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Face Liveness Detection")

    def test_existing_routes_unaffected(self):
        for name in ("ml_app:home", "ml_app:index", "ml_app:about"):
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200)

    def test_analyze_frame_endpoint_accepts_base64_image(self):
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", blank)
        self.assertTrue(ok)
        b64 = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

        response = self.client.post(
            reverse("ml_app:liveness_analyze_frame"),
            data=json.dumps({"image": b64}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["label"], "NO FACE")
        self.assertFalse(payload["face_detected"])
