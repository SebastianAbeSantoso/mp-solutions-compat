# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""``mediapipe.solutions.holistic`` built on the Tasks HolisticLandmarker."""

import collections
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mp_solutions_compat import _base, _types, config
from mp_solutions_compat.solutions.face_mesh import FACEMESH_NUM_LANDMARKS
from mp_solutions_compat.solutions.face_mesh import face_from_tasks
from mp_solutions_compat.solutions.face_mesh_connections import FACEMESH_CONTOURS  # noqa: F401 - re-export.
from mp_solutions_compat.solutions.face_mesh_connections import FACEMESH_TESSELATION  # noqa: F401 - re-export.
from mp_solutions_compat.solutions.hands import HandLandmark  # noqa: F401 - re-export.
from mp_solutions_compat.solutions.hands_connections import HAND_CONNECTIONS  # noqa: F401 - re-export.
from mp_solutions_compat.solutions.pose import _MODELS as _POSE_MODELS
from mp_solutions_compat.solutions.pose import PoseLandmark  # noqa: F401 - re-export.
from mp_solutions_compat.solutions.pose_connections import POSE_CONNECTIONS  # noqa: F401 - re-export.

_Result = collections.namedtuple("SolutionOutputs", [
    "pose_landmarks", "pose_world_landmarks", "left_hand_landmarks",
    "right_hand_landmarks", "face_landmarks", "segmentation_mask"])

_CONFIDENCE_GROUPS = (
    ("face detection confidence", ("min_face_detection_confidence",)),
    ("pose detection confidence", ("min_pose_detection_confidence",)),
    ("face presence/landmarks confidence",
     ("min_face_presence_confidence", "min_face_landmarks_confidence")),
    ("pose presence/landmarks confidence",
     ("min_pose_presence_confidence", "min_pose_landmarks_confidence")),
    ("hand landmarks confidence", ("min_hand_landmarks_confidence",)),
)


def _retry_hands(result, pose):
  """Check whether smoothed wrist visibility could change a hand detection."""
  if not pose.pose_landmarks:
    return False
  if not result.pose_landmarks:
    return True
  # Heavy hand detection changes near 0.1 in observed Tasks builds.
  for wrist, hand in ((PoseLandmark.LEFT_WRIST, result.left_hand_landmarks),
                      (PoseLandmark.RIGHT_WRIST, result.right_hand_landmarks)):
    tracked = result.pose_landmarks[wrist].visibility
    current = pose.pose_landmarks[0][wrist].visibility
    if tracked is None or current is None:
      return True
    if tracked < 0.1 <= current or (hand and current < 0.1 <= tracked):
      return True
  return False


class Holistic(_base.SolutionBase):
  """MediaPipe Holistic with the same arguments and results as mediapipe 0.10.21."""

  def __init__(self, static_image_mode=False, model_complexity=1, smooth_landmarks=True,
               enable_segmentation=False, smooth_segmentation=True,
               refine_face_landmarks=False, min_detection_confidence=0.5,
               min_tracking_confidence=0.5):
    super().__init__(static_image_mode)
    _base.validate_choice("model_complexity", model_complexity, _POSE_MODELS)
    self._complexity = model_complexity
    self._hybrid = self._static and config.holistic_hybrid
    self._recovery = None
    if self._static and config.holistic_face_recovery:
      from mp_solutions_compat._face_recovery import FaceRecovery
      self._recovery = FaceRecovery(min_detection_confidence, min_tracking_confidence)
    self._pose_task = None
    self._worker = None
    self._blank = None
    if not smooth_landmarks and not static_image_mode:
      _base.warn_once("holistic_smooth", "smooth_landmarks=False is not available in the "
                      "Tasks API; video results are smoothed.")
    if enable_segmentation and not smooth_segmentation and not static_image_mode:
      _base.warn_once("holistic_smooth_seg", "smooth_segmentation=False is not available in "
                      "the Tasks API; the mask is smoothed between frames.")
    self._seg = bool(enable_segmentation)
    self._keep = None if refine_face_landmarks else FACEMESH_NUM_LANDMARKS
    self._det = float(min_detection_confidence)
    self._trk = float(min_tracking_confidence)
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    vision = mp.tasks.vision
    if self._base_options is None:
      # The original Holistic bundle already contains Pose Lite.
      if self._complexity == 0:
        self._base_options = _base.base_options("holistic_landmarker.task")
      else:
        from mp_solutions_compat._bundles import holistic_options
        self._base_options = holistic_options(_POSE_MODELS[self._complexity])
    self._used = False
    self._image_size = None
    # Option names changed between mediapipe 1.x releases, so pass both spellings
    # and keep the ones this version accepts.
    options = _base.supported_options(
        vision.HolisticLandmarkerOptions,
        base_options=self._base_options,
        running_mode=self._running_mode,
        min_face_detection_confidence=self._det,
        min_pose_detection_confidence=self._det,
        min_face_presence_confidence=self._trk,
        min_face_landmarks_confidence=self._trk,
        min_pose_presence_confidence=self._trk,
        min_pose_landmarks_confidence=self._trk,
        min_hand_landmarks_confidence=self._trk,
        output_pose_segmentation_masks=self._seg and not self._hybrid,
        output_segmentation_mask=self._seg and not self._hybrid)
    mask_options = {"output_pose_segmentation_masks", "output_segmentation_mask"}
    if self._hybrid or (self._seg and mask_options.isdisjoint(options)):
      self._pose_task = self._create_pose(vision)
      if self._hybrid:
        self._worker = ThreadPoolExecutor(max_workers=1)
    for label, names in _CONFIDENCE_GROUPS:
      if not any(name in options for name in names):
        _base.warn_once(
            f"holistic_opt_{names[0]}",
            f"This MediaPipe version does not expose Holistic {label}; "
            "the configured confidence threshold is ignored.")
    self._options = vision.HolisticLandmarkerOptions(**options)
    return vision.HolisticLandmarker.create_from_options(self._options)

  def _create_pose(self, vision):
    from mp_solutions_compat._bundles import holistic_pose_options
    if not hasattr(vision, "PoseLandmarkerOptions") or not hasattr(vision, "PoseLandmarker"):
      raise RuntimeError("The installed MediaPipe version does not provide PoseLandmarker.")
    fields = getattr(vision.PoseLandmarkerOptions, "__dataclass_fields__", None)
    if self._seg and fields is not None and "output_segmentation_masks" not in fields:
      raise RuntimeError("This MediaPipe version does not expose Pose segmentation masks.")
    model = _POSE_MODELS[self._complexity] if self._complexity else None
    options = vision.PoseLandmarkerOptions(
        base_options=holistic_pose_options(model),
        running_mode=self._running_mode,
        min_pose_detection_confidence=self._det,
        min_pose_presence_confidence=self._trk,
        min_tracking_confidence=self._trk,
        output_segmentation_masks=self._seg)
    return vision.PoseLandmarker.create_from_options(options)

  def close(self):
    try:
      if getattr(self, "_recovery", None) is not None:
        self._recovery.close()
    finally:
      super().close()

  def _close_task(self):
    self._options = None
    worker = getattr(self, "_worker", None)
    if worker is not None:
      worker.shutdown()
      self._worker = None
    self._blank = None
    pose = getattr(self, "_pose_task", None)
    self._pose_task = None
    try:
      if pose is not None:
        pose.close()
    finally:
      super()._close_task()

  def _restart_holistic(self):
    landmarker = type(self._task)
    super()._close_task()
    self._task = landmarker.create_from_options(self._options)
    self._used = False

  def _detect(self, image):
    if self._hybrid:
      # Older Holistic graphs smooth masks internally even without mask output.
      size = (image.height, image.width)
      if size != self._image_size:
        if self._used:
          self._restart_holistic()
        self._image_size = size
        self._blank = None
      # A blank frame clears the tracking ROI but leaves pose smoothing active.
      # A separate IMAGE task supplies independent landmarks and masks.
      future = self._worker.submit(self._pose_task.detect, image)
      try:
        if self._used:
          if self._blank is None:
            self._blank = _base.to_mp_image(np.zeros((*size, 3), dtype=np.uint8))
          self._task.detect(self._blank)
        result = self._task.detect(image)
      finally:
        pose = future.result()
      if self._used and self._complexity == 2 and _retry_hands(result, pose):
        # The independent Pose result is still valid. Only replace Holistic.
        self._restart_holistic()
        result = self._task.detect(image)
      self._used = True
      return result, pose

    if self._static:
      if self._used:
        self.reset()
      self._used = True
    elif self._seg:
      size = (image.height, image.width)
      if self._image_size is not None and size != self._image_size:
        self.reset()
      self._image_size = size
    result = self._run(image, "detect", "detect_for_video")
    if self._pose_task is None:
      return result, None
    if self._static:
      return result, self._pose_task.detect(image)
    return result, self._pose_task.detect_for_video(image, self._timestamp_ms)

  def process(self, image):
    """Process an RGB image and return pose, hand and face landmarks, or None for each."""
    mp_image = _base.to_mp_image(image)
    if self._task is None:
      raise ValueError("Closed solution graph.")
    result, extra = self._detect(mp_image)

    def hand(points):
      return _types.NormalizedLandmarkList.from_tasks(points) if points else None

    pose = world = None
    points, spatial = result.pose_landmarks, result.pose_world_landmarks
    if self._hybrid:
      if not extra.pose_landmarks:
        return _Result(None, None, None, None, None, None)
      points, spatial = extra.pose_landmarks[0], extra.pose_world_landmarks[0]
    if points:
      pose = _types.NormalizedLandmarkList.from_tasks(points, presence=False)
      world = _types.LandmarkList.from_tasks(spatial, presence=False)
    face = face_from_tasks(result.face_landmarks, self._keep) if result.face_landmarks else None
    if face is None and pose is not None and self._recovery is not None:
      face = self._recovery.detect(mp_image.numpy_view(), points, self._keep)
    mask = None
    if self._seg and pose is not None:
      if extra is None:
        mask = _base.mask_to_array(result.segmentation_mask)
      elif extra.segmentation_masks:
        mask = _base.mask_to_array(extra.segmentation_masks[0])
    return _Result(pose, world, hand(result.left_hand_landmarks),
                   hand(result.right_hand_landmarks), face, mask)
