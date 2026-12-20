# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
# PoseLandmark is copied from MediaPipe (Copyright 2020 The MediaPipe Authors, Apache-2.0).
"""``mediapipe.solutions.pose`` built on the Tasks PoseLandmarker."""

import collections
import enum

from mp_solutions_compat import _base, _types
from mp_solutions_compat.solutions.pose_connections import POSE_CONNECTIONS  # noqa: F401


class PoseLandmark(enum.IntEnum):
  """The 33 pose landmarks."""
  NOSE = 0
  LEFT_EYE_INNER = 1
  LEFT_EYE = 2
  LEFT_EYE_OUTER = 3
  RIGHT_EYE_INNER = 4
  RIGHT_EYE = 5
  RIGHT_EYE_OUTER = 6
  LEFT_EAR = 7
  RIGHT_EAR = 8
  MOUTH_LEFT = 9
  MOUTH_RIGHT = 10
  LEFT_SHOULDER = 11
  RIGHT_SHOULDER = 12
  LEFT_ELBOW = 13
  RIGHT_ELBOW = 14
  LEFT_WRIST = 15
  RIGHT_WRIST = 16
  LEFT_PINKY = 17
  RIGHT_PINKY = 18
  LEFT_INDEX = 19
  RIGHT_INDEX = 20
  LEFT_THUMB = 21
  RIGHT_THUMB = 22
  LEFT_HIP = 23
  RIGHT_HIP = 24
  LEFT_KNEE = 25
  RIGHT_KNEE = 26
  LEFT_ANKLE = 27
  RIGHT_ANKLE = 28
  LEFT_HEEL = 29
  RIGHT_HEEL = 30
  LEFT_FOOT_INDEX = 31
  RIGHT_FOOT_INDEX = 32


_MODELS = {0: "pose_landmarker_lite.task", 1: "pose_landmarker_full.task", 2: "pose_landmarker_heavy.task"}
_Result = collections.namedtuple(
    "SolutionOutputs", ["pose_landmarks", "pose_world_landmarks", "segmentation_mask"])


class Pose(_base.SolutionBase):
  """MediaPipe Pose with the same arguments and results as mediapipe 0.10.21."""

  def __init__(self, static_image_mode=False, model_complexity=1, smooth_landmarks=True,
               enable_segmentation=False, smooth_segmentation=True,
               min_detection_confidence=0.5, min_tracking_confidence=0.5):
    super().__init__(static_image_mode)
    _base.validate_choice("model_complexity", model_complexity, _MODELS)
    if not smooth_landmarks and not static_image_mode:
      _base.warn_once("pose_smooth", "smooth_landmarks=False is not available in the Tasks API; "
                      "video results are smoothed.")
    if enable_segmentation and not smooth_segmentation and not static_image_mode:
      _base.warn_once("pose_smooth_seg", "smooth_segmentation=False is not available in the "
                      "Tasks API; the segmentation mask is used as the Tasks model returns it.")
    self._model = _MODELS[model_complexity]
    self._seg = bool(enable_segmentation)
    self._det = float(min_detection_confidence)
    self._trk = float(min_tracking_confidence)
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    vision = mp.tasks.vision
    if self._base_options is None:
      self._base_options = _base.base_options(self._model)
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=self._base_options,
        running_mode=self._running_mode,
        num_poses=1,
        min_pose_detection_confidence=self._det,
        min_pose_presence_confidence=self._trk,
        min_tracking_confidence=self._trk,
        output_segmentation_masks=self._seg))

  def process(self, image):
    """Process an RGB image and return the pose landmarks, or None for each field."""
    result = self._run(_base.to_mp_image(image), "detect", "detect_for_video")
    if not result.pose_landmarks:
      return _Result(None, None, None)
    mask = None
    if self._seg and result.segmentation_masks:
      mask = _base.mask_to_array(result.segmentation_masks[0])
    # The old pose landmarks had visibility but no presence field.
    return _Result(
        _types.NormalizedLandmarkList.from_tasks(result.pose_landmarks[0], presence=False),
        _types.LandmarkList.from_tasks(result.pose_world_landmarks[0], presence=False), mask)
