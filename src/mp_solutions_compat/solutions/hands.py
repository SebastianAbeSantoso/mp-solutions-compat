# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
# HandLandmark is copied from MediaPipe (Copyright 2020 The MediaPipe Authors, Apache-2.0).
"""``mediapipe.solutions.hands`` built on the Tasks HandLandmarker."""

import collections
import enum

from mp_solutions_compat import _base, _types, config
from mp_solutions_compat.solutions.hands_connections import HAND_CONNECTIONS  # noqa: F401
from mp_solutions_compat.solutions.hands_connections import HAND_PALM_CONNECTIONS  # noqa: F401


class HandLandmark(enum.IntEnum):
  """The 21 hand landmarks."""
  WRIST = 0
  THUMB_CMC = 1
  THUMB_MCP = 2
  THUMB_IP = 3
  THUMB_TIP = 4
  INDEX_FINGER_MCP = 5
  INDEX_FINGER_PIP = 6
  INDEX_FINGER_DIP = 7
  INDEX_FINGER_TIP = 8
  MIDDLE_FINGER_MCP = 9
  MIDDLE_FINGER_PIP = 10
  MIDDLE_FINGER_DIP = 11
  MIDDLE_FINGER_TIP = 12
  RING_FINGER_MCP = 13
  RING_FINGER_PIP = 14
  RING_FINGER_DIP = 15
  RING_FINGER_TIP = 16
  PINKY_MCP = 17
  PINKY_PIP = 18
  PINKY_DIP = 19
  PINKY_TIP = 20


_Result = collections.namedtuple(
    "SolutionOutputs", ["multi_hand_landmarks", "multi_hand_world_landmarks", "multi_handedness"])

_SWAP = {"Left": "Right", "Right": "Left"}
_INDEX = {"Left": 0, "Right": 1}


def handedness_from_tasks(category):
  """Convert a Tasks handedness category to the old ClassificationList."""
  label = category.category_name or category.display_name or ""
  if config.legacy_handedness:
    label = _SWAP.get(label, label)
  return _types.ClassificationList([
      _types.Classification(index=_INDEX.get(label, category.index), score=category.score, label=label)])


class Hands(_base.SolutionBase):
  """MediaPipe Hands with the same arguments and results as mediapipe 0.10.21."""

  def __init__(self, static_image_mode=False, max_num_hands=2, model_complexity=1,
               min_detection_confidence=0.5, min_tracking_confidence=0.5):
    super().__init__(static_image_mode)
    _base.validate_choice("model_complexity", model_complexity, (0, 1))
    self._complexity = model_complexity
    self._num = int(max_num_hands)
    self._det = float(min_detection_confidence)
    self._trk = float(min_tracking_confidence)
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    vision = mp.tasks.vision
    if self._base_options is None:
      if self._complexity == 0:
        from mp_solutions_compat._bundles import hand_lite_options
        self._base_options = hand_lite_options()
      else:
        self._base_options = _base.base_options("hand_landmarker.task")
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=self._base_options,
        running_mode=self._running_mode,
        num_hands=self._num,
        min_hand_detection_confidence=self._det,
        min_hand_presence_confidence=self._trk,
        min_tracking_confidence=self._trk))

  def process(self, image):
    """Process an RGB image and return the landmarks and handedness of each hand.

    Each field is None when no hand is found.
    """
    result = self._run(_base.to_mp_image(image), "detect", "detect_for_video")
    if not result.hand_landmarks:
      return _Result(None, None, None)
    return _Result(
        [_types.NormalizedLandmarkList.from_tasks(hand) for hand in result.hand_landmarks],
        [_types.LandmarkList.from_tasks(hand) for hand in result.hand_world_landmarks],
        [handedness_from_tasks(categories[0]) for categories in result.handedness])
