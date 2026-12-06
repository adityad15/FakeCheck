import os
from unittest.mock import patch

import numpy as np
import torch
from django.test import SimpleTestCase
from torch import nn

from .views import (
    CLASS_LABELS,
    Model,
    get_accurate_model,
    predict,
    train_transforms,
    validation_dataset,
)


class PredictionPipelineTests(SimpleTestCase):
    def test_notebook_sequence_length_selects_matching_checkpoint(self):
        checkpoint = get_accurate_model(10)

        self.assertIn("_10_frames_", os.path.basename(checkpoint))

    def test_model_averages_lstm_outputs_across_frames(self):
        class FeatureEncoder(nn.Module):
            def forward(self, images):
                return images[:, :1, :1, :1].expand(-1, 2048, 1, 1)

        class FakeResNeXt:
            def children(self):
                return [FeatureEncoder(), nn.Identity(), nn.Identity()]

        class EchoLSTM(nn.Module):
            def forward(self, sequence, state):
                return sequence, None

        with patch("ml_app.views.models.resnext50_32x4d", return_value=FakeResNeXt()):
            model = Model(2)
        model.lstm = EchoLSTM()
        model.dp = nn.Identity()
        with torch.no_grad():
            model.linear1.weight.zero_()
            model.linear1.weight[0, 0] = 1
            model.linear1.bias.zero_()
            model.linear1.bias[1] = 1.75

        frames = torch.zeros(1, 2, 3, 1, 1)
        frames[0, 0, 0, 0, 0] = 1
        frames[0, 1, 0, 0, 0] = 2
        _, logits = model(frames)

        self.assertEqual(logits.argmax(dim=1).item(), 1)

    def test_prediction_returns_class_probability_and_training_label(self):
        class FixedLogitModel(nn.Module):
            def forward(self, images):
                logits = images.new_tensor([[0.0, 2.0]])
                return None, logits

        class_index, confidence = predict(
            FixedLogitModel(), torch.zeros(1, 1, 3, 112, 112)
        )

        self.assertEqual(CLASS_LABELS[class_index], "REAL")
        self.assertAlmostEqual(confidence, torch.softmax(torch.tensor([0.0, 2.0]), dim=0)[1].item())

    def test_video_dataset_keeps_full_first_frames_in_bgr_order(self):
        frames = [
            np.full((4, 4, 3), (10, 20, 30), dtype=np.uint8),
            np.full((4, 4, 3), (40, 50, 60), dtype=np.uint8),
        ]
        dataset = validation_dataset(
            ["video.mp4"],
            sequence_length=2,
            transform=train_transforms,
        )
        dataset.frame_extract = lambda path: iter(frames)

        video_tensor = dataset[0]

        self.assertEqual(tuple(video_tensor.shape), (1, 2, 3, 112, 112))
        expected_first_pixel = [
            (10 / 255 - 0.485) / 0.229,
            (20 / 255 - 0.456) / 0.224,
            (30 / 255 - 0.406) / 0.225,
        ]
        for actual, expected in zip(video_tensor[0, 0, :, 0, 0], expected_first_pixel):
            self.assertAlmostEqual(actual.item(), expected, places=5)
