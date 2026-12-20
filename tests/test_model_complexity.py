# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise model selection, legacy output shapes and resets with real images."""
import io
from pathlib import Path
import shutil
import zipfile

import mediapipe as mp
import numpy as np
import pytest

from mp_solutions_compat import _bundles, _models


def _rgb(path):
  cv2 = pytest.importorskip("cv2")
  return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize("name", ["palm_detection_lite.tflite", "hand_landmark_lite.tflite"])
def test_missing_lite_asset_reports_download_url(monkeypatch, tmp_path, name):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "1")
  with pytest.raises(FileNotFoundError) as error:
    _models.model_path(name)
  assert f"https://storage.googleapis.com/mediapipe-assets/{name}" in str(error.value)


def test_lite_uses_both_legacy_networks():
  with zipfile.ZipFile(io.BytesIO(_bundles.hand_lite_bundle())) as bundle:
    for member, source in [
        ("hand_detector.tflite", "palm_detection_lite.tflite"),
        ("hand_landmarks_detector.tflite", "hand_landmark_lite.tflite"),
    ]:
      model = bundle.read(member)
      assert model[4:8] == b"TFL3"
      assert b"TFLITE_METADATA" in model
      assert model.endswith(Path(_models.model_path(source)).read_bytes())


@pytest.mark.parametrize("complexity,files", [
    (0, ("palm_detection_lite.tflite", "hand_landmark_lite.tflite")),
    (1, ("hand_landmarker.task",)),
])
def test_hands_complexity(data_dir, tmp_path, monkeypatch, complexity, files):
  # Only the selected variant is available, even on a fully populated CI cache.
  for name in files:
    shutil.copyfile(_models.model_path(name), tmp_path / name)
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "1")
  rgb = _rgb(data_dir / "victory.jpg")
  with mp.solutions.hands.Hands(model_complexity=complexity) as hands:
    for _ in range(2):
      result = hands.process(rgb)
      assert len(result.multi_hand_landmarks[0].landmark) == 21
      assert len(result.multi_hand_world_landmarks[0].landmark) == 21
      assert result.multi_handedness[0].classification[0].label in ("Left", "Right")
    hands.reset()
    assert hands.process(rgb).multi_hand_landmarks


@pytest.mark.parametrize("complexity,variant", [(0, "lite"), (1, "full"), (2, "heavy")])
def test_holistic_pose_model(data_dir, complexity, variant):
  rgb = _rgb(data_dir / "pose.jpg")
  with mp.solutions.holistic.Holistic(model_complexity=complexity, enable_segmentation=True) as h:
    options = h._base_options
    if variant == "lite":
      path = _models.model_path("holistic_landmarker.task")
      assert options.model_asset_path == path or options.model_asset_buffer == Path(path).read_bytes()
    else:
      target = "pose_landmarks_detector.tflite"
      with zipfile.ZipFile(io.BytesIO(options.model_asset_buffer)) as combined, \
           zipfile.ZipFile(_models.model_path("holistic_landmarker.task")) as original, \
           zipfile.ZipFile(_models.model_path(f"pose_landmarker_{variant}.task")) as pose:
        assert combined.namelist() == original.namelist()
        for name in original.namelist():
          assert combined.read(name) == (pose if name == target else original).read(name)
    for _ in range(2):
      result = h.process(rgb)
      assert len(result.pose_landmarks.landmark) == 33
      assert len(result.pose_world_landmarks.landmark) == 33
      assert result.segmentation_mask.shape == rgb.shape[:2]
      assert np.isfinite(result.segmentation_mask).all()
    h.reset()
    assert h._base_options is options
  assert h._base_options is None


def test_static_holistic_does_not_track_between_images(data_dir):
  rgb = _rgb(data_dir / "pose.jpg")
  with mp.solutions.holistic.Holistic(static_image_mode=True) as h:
    h.process(_rgb(data_dir / "portrait.jpg"))
    result = h.process(rgb)
    assert result.left_hand_landmarks and result.right_hand_landmarks
    assert result.segmentation_mask is None
  with pytest.raises(ValueError, match="Closed"):
    h.process(rgb)
