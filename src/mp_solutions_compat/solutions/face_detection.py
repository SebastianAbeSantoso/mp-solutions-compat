# Copyright 2026 The mp-solutions-compat authors. Apache-2.0.
# FaceKeyPoint and get_key_point follow MediaPipe (Copyright 2021 The MediaPipe Authors, Apache-2.0).
"""mp.solutions.face_detection on top of the Tasks FaceDetector."""
import enum

from mp_solutions_compat import _base, _types


class FaceKeyPoint(enum.IntEnum):
  """The enum type of the six face detection key points."""
  RIGHT_EYE = 0
  LEFT_EYE = 1
  NOSE_TIP = 2
  MOUTH_CENTER = 3
  RIGHT_EAR_TRAGION = 4
  LEFT_EAR_TRAGION = 5


def get_key_point(detection, key_point_enum):
  """Returns a face key point (with .x and .y) by its FaceKeyPoint type."""
  if not detection or not detection.location_data:
    return None
  return detection.location_data.relative_keypoints[key_point_enum]


_Result = _base.make_result("SolutionOutputs", ["detections"])
_MODELS = {0: "blaze_face_short_range.tflite", 1: "blaze_face_full_range.tflite"}


class FaceDetection(_base.SolutionBase):
  """MediaPipe Face Detection, same arguments and results as mediapipe 0.10.21."""

  def __init__(self, min_detection_confidence=0.5, model_selection=0):
    super().__init__(static_image_mode=True)
    if model_selection not in _MODELS:
      raise ValueError("model_selection must be 0 or 1.")
    self._model = _MODELS[model_selection]
    self._det = float(min_detection_confidence)
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    V = mp.tasks.vision
    return V.FaceDetector.create_from_options(V.FaceDetectorOptions(
        base_options=_base.base_options(self._model),
        running_mode=self._running_mode,
        min_detection_confidence=self._det))

  def process(self, image):
    h, w = image.shape[:2] if hasattr(image, "shape") else (1, 1)
    r = self._run(_base.to_mp_image(image), "detect", "detect_for_video")
    if not r.detections:
      return _Result(None)
    out = []
    for d in r.detections:
      b = d.bounding_box
      box = _types.RelativeBoundingBox(b.origin_x / w, b.origin_y / h, b.width / w, b.height / h)
      kps = [_types.RelativeKeypoint(k.x, k.y) for k in (d.keypoints or [])]
      score = d.categories[0].score if d.categories else 0.0
      out.append(_types.Detection(score, _types.LocationData(box, kps)))
    return _Result(out)
