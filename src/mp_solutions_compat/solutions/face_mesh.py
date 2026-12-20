# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""``mediapipe.solutions.face_mesh`` built on the Tasks FaceLandmarker."""

import collections

from mp_solutions_compat import _base, _types
from mp_solutions_compat.solutions.face_mesh_connections import *  # noqa: F401,F403 - re-export.

FACEMESH_NUM_LANDMARKS = 468
FACEMESH_NUM_LANDMARKS_WITH_IRISES = 478

_Result = collections.namedtuple("SolutionOutputs", ["multi_face_landmarks"])


def face_from_tasks(points, keep=None):
  """Convert Tasks face landmarks to the old list, which had no visibility or presence."""
  return _types.NormalizedLandmarkList(
      _types.NormalizedLandmark(p.x, p.y, p.z) for p in points[:keep])


class FaceMesh(_base.SolutionBase):
  """MediaPipe Face Mesh with the same arguments and results as mediapipe 0.10.21.

  The Tasks model always finds the 10 iris points. With refine_landmarks=False
  they are dropped, so each face has 468 landmarks as before.
  """

  def __init__(self, static_image_mode=False, max_num_faces=1, refine_landmarks=False,
               min_detection_confidence=0.5, min_tracking_confidence=0.5):
    super().__init__(static_image_mode)
    self._num = int(max_num_faces)
    self._keep = None if refine_landmarks else FACEMESH_NUM_LANDMARKS
    self._det = float(min_detection_confidence)
    self._trk = float(min_tracking_confidence)
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    vision = mp.tasks.vision
    if self._base_options is None:
      self._base_options = _base.base_options("face_landmarker.task")
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=self._base_options,
        running_mode=self._running_mode,
        num_faces=self._num,
        min_face_detection_confidence=self._det,
        min_face_presence_confidence=self._trk,
        min_tracking_confidence=self._trk))

  def process(self, image):
    """Process an RGB image and return the landmarks of each face, or None."""
    result = self._run(_base.to_mp_image(image), "detect", "detect_for_video")
    if not result.face_landmarks:
      return _Result(None)
    return _Result([face_from_tasks(face, self._keep) for face in result.face_landmarks])
