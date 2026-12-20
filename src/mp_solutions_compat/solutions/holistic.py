# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""``mediapipe.solutions.holistic`` built on the Tasks HolisticLandmarker."""

import collections

from mp_solutions_compat import _base, _types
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


class Holistic(_base.SolutionBase):
  """MediaPipe Holistic with the same arguments and results as mediapipe 0.10.21."""

  def __init__(self, static_image_mode=False, model_complexity=1, smooth_landmarks=True,
               enable_segmentation=False, smooth_segmentation=True,
               refine_face_landmarks=False, min_detection_confidence=0.5,
               min_tracking_confidence=0.5):
    super().__init__(static_image_mode)
    _base.validate_choice("model_complexity", model_complexity, _POSE_MODELS)
    self._complexity = model_complexity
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
        output_pose_segmentation_masks=self._seg,
        output_segmentation_mask=self._seg)
    mask_options = {"output_pose_segmentation_masks", "output_segmentation_mask"}
    if self._seg and mask_options.isdisjoint(options):
      raise RuntimeError("This MediaPipe version does not expose Holistic segmentation masks.")
    for label, names in _CONFIDENCE_GROUPS:
      if not any(name in options for name in names):
        _base.warn_once(
            f"holistic_opt_{names[0]}",
            f"This MediaPipe version does not expose Holistic {label}; "
            "the configured confidence threshold is ignored.")
    return vision.HolisticLandmarker.create_from_options(
        vision.HolisticLandmarkerOptions(**options))

  def process(self, image):
    """Process an RGB image and return pose, hand and face landmarks, or None for each."""
    mp_image = _base.to_mp_image(image)
    if self._task is None:
      raise ValueError("Closed solution graph.")
    # Holistic can carry tracking and mask state across unrelated IMAGE calls.
    if self._static:
      if self._used:
        self.reset()
      self._used = True
    elif self._seg:
      size = (mp_image.height, mp_image.width)
      if self._image_size is not None and size != self._image_size:
        self.reset()
      self._image_size = size
    result = self._run(mp_image, "detect", "detect_for_video")

    def hand(points):
      return _types.NormalizedLandmarkList.from_tasks(points) if points else None

    pose = world = None
    if result.pose_landmarks:
      # The old pose landmarks had visibility but no presence field.
      pose = _types.NormalizedLandmarkList.from_tasks(result.pose_landmarks, presence=False)
      world = _types.LandmarkList.from_tasks(result.pose_world_landmarks, presence=False)
    face = face_from_tasks(result.face_landmarks, self._keep) if result.face_landmarks else None
    mask = _base.mask_to_array(result.segmentation_mask) if self._seg else None
    return _Result(pose, world, hand(result.left_hand_landmarks),
                   hand(result.right_hand_landmarks), face, mask)
