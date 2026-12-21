# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import mediapipe as mp
import numpy as np
import pytest

from mp_solutions_compat import config
from mp_solutions_compat._face_recovery import FaceRecovery


@pytest.mark.parametrize("static,enabled", [(True, False), (False, True), (True, True)])
def test_recovery_only_for_missing_static_faces(monkeypatch, data_dir, static, enabled):
  cv2 = pytest.importorskip("cv2")
  monkeypatch.setattr(config, "holistic_face_recovery", enabled)
  with mp.solutions.holistic.Holistic(static_image_mode=static) as h:
    assert (h._recovery is not None) == (static and enabled)
    if h._recovery is not None:
      monkeypatch.setattr(h._recovery, "detect", lambda *_: pytest.fail("unexpected retry"))
    portrait = cv2.imread(str(data_dir / "portrait.jpg"))
    assert h.process(np.zeros_like(portrait)).face_landmarks is None
    assert h.process(cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB)).face_landmarks


def test_crop_coordinates_and_rejection(monkeypatch):
  pytest.importorskip("cv2")
  recovery = FaceRecovery(0.5, 0.5)
  rgb = np.zeros((100, 200, 3), np.uint8)
  pose = [SimpleNamespace(x=0.25, y=0.4) for _ in range(33)]
  assert recovery.detect(rgb, pose, None) is None
  pose[7].x, pose[8].x = 0.2, 0.3
  points = [SimpleNamespace(x=0.5, y=0.5, z=-0.1) for _ in range(478)]
  task = SimpleNamespace(detect=lambda _: SimpleNamespace(face_landmarks=[points]))
  monkeypatch.setattr(recovery, "_task", lambda _: task)
  face = recovery.detect(rgb, pose, 468)
  assert len(face.landmark) == 468
  tip = face.landmark[1]
  assert (tip.x, tip.y, tip.z) == pytest.approx((0.25, 0.4, -0.01))
  points[1].x = 0.95
  assert recovery.detect(rgb, pose, None) is None
  pose[0].x = np.nan
  assert recovery.detect(rgb, pose, None) is None
