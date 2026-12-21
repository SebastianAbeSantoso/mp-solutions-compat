# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Pose-guided retries for missing Holistic faces in independent photos."""

from contextlib import ExitStack

import numpy as np

from mp_solutions_compat import _base, _types
from mp_solutions_compat.solutions.pose import PoseLandmark


_SIZE = 256
_SCALES = ((2, 0), (3, 0), (5, 0))
_ROTATIONS = ((2.5, 30), (3, 45), (2, 45))


class FaceRecovery:
  """Keep the independent IMAGE tasks across Holistic graph resets."""

  def __init__(self, detection, presence):
    self._detection = float(detection)
    self._presence = float(presence)
    self._tasks = {}
    self._stack = ExitStack()

  def close(self):
    self._tasks.clear()
    self._stack.close()

  def _task(self, full_range):
    if full_range not in self._tasks:
      import mediapipe as mp
      from mp_solutions_compat._bundles import full_range_face_options
      vision = mp.tasks.vision
      base = full_range_face_options() if full_range else _base.base_options("face_landmarker.task")
      options = vision.FaceLandmarkerOptions(
          base_options=base, running_mode=vision.RunningMode.IMAGE,
          min_face_detection_confidence=self._detection,
          min_face_presence_confidence=self._presence)
      task = vision.FaceLandmarker.create_from_options(options)
      self._stack.callback(task.close)
      self._tasks[full_range] = task
    return self._tasks[full_range]

  def detect(self, rgb, pose, keep):
    height, width = rgb.shape[:2]
    dims = np.array([width, height])
    nose, left, right = np.array([(pose[i].x, pose[i].y) for i in (
        PoseLandmark.NOSE, PoseLandmark.LEFT_EAR, PoseLandmark.RIGHT_EAR)]) * dims
    if not np.isfinite([nose, left, right]).all() or np.any((nose < 0) | (nose >= dims)):
      return None
    radius = max(np.linalg.norm(left - nose), np.linalg.norm(right - nose))
    if radius < 1:
      return None
    try:
      import cv2
    except ImportError as exc:
      raise ImportError("Holistic face recovery requires OpenCV. Install opencv-python "
                        "or opencv-python-headless.") from exc

    # The projected nose moves away from the ear midpoint in profile.
    midpoint = (left + right) / 2
    center = (nose + midpoint) / 2
    profile = np.linalg.norm(midpoint - nose) > 0.35 * radius
    passes = ((True, _SCALES), (False, _ROTATIONS)) if profile else ((False, _SCALES),)
    for full_range, crops in passes:
      task = self._task(full_range)
      for scale, angle in crops:
        side = scale * radius
        matrix = cv2.getRotationMatrix2D(tuple(center), angle, _SIZE / side)
        matrix[:, 2] += _SIZE / 2 - center
        crop = cv2.warpAffine(rgb, matrix, (_SIZE, _SIZE), flags=cv2.INTER_CUBIC)
        if angle == 45:
          crop = cv2.addWeighted(crop, 2.5, cv2.GaussianBlur(crop, (0, 0), 4), -1.5, 0)
        faces = task.detect(_base.to_mp_image(crop)).face_landmarks
        if not faces:
          continue
        points = faces[0][:keep]
        xy = np.array([(p.x, p.y) for p in points]) * _SIZE
        original = cv2.transform(xy[None], cv2.invertAffineTransform(matrix))[0]
        # Face mesh index 1 is the nose tip. Reject faces belonging to a bystander.
        if np.linalg.norm(original[1] - nose) <= 0.65 * radius:
          return _types.NormalizedLandmarkList(
              _types.NormalizedLandmark(x, y, p.z * side / width)
              for (x, y), p in zip(original / dims, points))
    return None
