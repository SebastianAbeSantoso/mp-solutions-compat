# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
# FaceKeyPoint and get_key_point follow MediaPipe 0.10.21
# (Copyright 2021 The MediaPipe Authors, Apache-2.0).
"""``mediapipe.solutions.face_detection`` built on the Tasks FaceDetector."""

import collections
import enum

from mp_solutions_compat import _base, _types


class FaceKeyPoint(enum.IntEnum):
  """The six face detection key points."""
  RIGHT_EYE = 0
  LEFT_EYE = 1
  NOSE_TIP = 2
  MOUTH_CENTER = 3
  RIGHT_EAR_TRAGION = 4
  LEFT_EAR_TRAGION = 5


def get_key_point(detection, key_point_enum):
  """Return the key point (with ``.x`` and ``.y``) for a FaceKeyPoint, or None."""
  if not detection or not detection.location_data:
    return None
  return detection.location_data.relative_keypoints[key_point_enum]


_Result = collections.namedtuple("SolutionOutputs", ["detections"])
_MODELS = {0: "blaze_face_short_range.tflite", 1: "blaze_face_full_range.tflite"}


class FaceDetection(_base.SolutionBase):
  """MediaPipe Face Detection with the same arguments and results as mediapipe 0.10.21."""

  def __init__(self, min_detection_confidence=0.5, model_selection=0):
    super().__init__(static_image_mode=True)
    _base.validate_choice("model_selection", model_selection, _MODELS)
    self._model = _MODELS[model_selection]
    self._det = float(min_detection_confidence)
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    vision = mp.tasks.vision
    if self._base_options is None:
      self._base_options = _base.base_options(self._model)
    return vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=self._base_options,
        running_mode=self._running_mode,
        min_detection_confidence=self._det))

  def process(self, image):
    """Process an RGB image and return a detection for each face, or None."""
    mp_image = _base.to_mp_image(image)
    width, height = mp_image.width, mp_image.height
    result = self._run(mp_image, "detect", "detect_for_video")
    if not result.detections:
      return _Result(None)
    detections = []
    for detection in result.detections:
      # Tasks gives the box in pixels; the old API gave it relative to the image.
      box = detection.bounding_box
      relative_box = _types.RelativeBoundingBox(
          box.origin_x / width, box.origin_y / height, box.width / width, box.height / height)
      keypoints = [_types.RelativeKeypoint(k.x, k.y) for k in (detection.keypoints or [])]
      score = detection.categories[0].score if detection.categories else 0.0
      detections.append(_types.Detection(score, _types.LocationData(relative_box, keypoints)))
    return _Result(detections)
