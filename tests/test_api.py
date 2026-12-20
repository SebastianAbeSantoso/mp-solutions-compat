# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Checks that need no models: the import hook, result types and drawing."""
import sys

import numpy as np
import pytest

import mp_solutions_compat
from mp_solutions_compat import _types


def test_install_adds_solutions():
  import mediapipe as mp
  assert mp_solutions_compat.install() or mp.solutions.__name__.startswith("mediapipe")
  assert hasattr(mp.solutions, "hands")
  assert "mediapipe.solutions.hands" in sys.modules
  from mediapipe.python.solutions import drawing_utils  # noqa: F401
  from mediapipe.framework.formats import landmark_pb2  # noqa: F401


def test_enums_and_connections():
  import mediapipe as mp
  assert mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP == 8
  assert mp.solutions.pose.PoseLandmark.RIGHT_FOOT_INDEX == 32
  assert len(mp.solutions.hands.HAND_CONNECTIONS) == 21
  assert len(mp.solutions.pose.POSE_CONNECTIONS) == 35
  assert len(mp.solutions.face_mesh.FACEMESH_TESSELATION) == 2556
  assert mp.solutions.face_detection.FaceKeyPoint.NOSE_TIP == 2


def test_landmark_fields():
  lm = _types.NormalizedLandmark(0.1, 0.2, 0.3)
  assert not lm.HasField("visibility") and lm.visibility == 0.0
  lm2 = _types.NormalizedLandmark(0.1, 0.2, 0.3, visibility=0.9)
  assert lm2.HasField("visibility") and lm2.visibility == pytest.approx(0.9)
  lst = _types.NormalizedLandmarkList([lm, lm2])
  assert lst.landmark[1].visibility == pytest.approx(0.9)
  assert "visibility: 0.9" in repr(lst)


def test_message_to_dict():
  c = _types.ClassificationList([_types.Classification(index=1, score=0.5, label="Right")])
  assert c.to_dict() == {"classification": [{"index": 1, "score": 0.5, "label": "Right"}]}
  pytest.importorskip("google.protobuf")
  from google.protobuf.json_format import MessageToDict
  assert MessageToDict(c)["classification"][0]["label"] == "Right"


def test_landmark_pb2_building_and_drawing():
  import mediapipe as mp
  from mediapipe.framework.formats import landmark_pb2
  pytest.importorskip("cv2")
  lst = landmark_pb2.NormalizedLandmarkList()
  lst.landmark.extend([landmark_pb2.NormalizedLandmark(x=0.2 * i, y=0.5, z=0) for i in range(1, 4)])
  img = np.zeros((50, 50, 3), np.uint8)
  mp.solutions.drawing_utils.draw_landmarks(img, lst, [(0, 1), (1, 2)])
  assert img.any()


def test_bad_input_raises_value_error():
  from mp_solutions_compat import _base
  with pytest.raises(ValueError):
    _base.to_mp_image(np.zeros((4, 4), np.uint8))


def test_repr_escapes_quotes_and_backslashes():
  c = _types.Classification(label='say "hi" \\ bye')
  assert 'label: "say \\"hi\\" \\\\ bye"' in repr(c)


def test_ignored_arguments_warn_once():
  from mp_solutions_compat import _base
  key = object()
  with pytest.warns(UserWarning, match="smooth_segmentation") as captured:
    for _ in range(2):
      _base.warn_once(key, "smooth_segmentation=False is not available")
  assert len(captured) == 1
