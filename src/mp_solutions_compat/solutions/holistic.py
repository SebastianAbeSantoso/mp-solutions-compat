# Copyright 2026 The mp-solutions-compat authors. Apache-2.0.
"""mp.solutions.holistic on top of the Tasks HolisticLandmarker."""
from mp_solutions_compat import _base, _types
from mp_solutions_compat.solutions.face_mesh_connections import FACEMESH_CONTOURS  # noqa: F401
from mp_solutions_compat.solutions.face_mesh_connections import FACEMESH_TESSELATION  # noqa: F401
from mp_solutions_compat.solutions.hands import HandLandmark  # noqa: F401
from mp_solutions_compat.solutions.hands_connections import HAND_CONNECTIONS  # noqa: F401
from mp_solutions_compat.solutions.pose import PoseLandmark  # noqa: F401
from mp_solutions_compat.solutions.pose_connections import POSE_CONNECTIONS  # noqa: F401

_Result = _base.make_result("SolutionOutputs", [
    "pose_landmarks", "pose_world_landmarks", "left_hand_landmarks",
    "right_hand_landmarks", "face_landmarks", "segmentation_mask"])


class Holistic(_base.SolutionBase):
  """MediaPipe Holistic, same arguments and results as mediapipe 0.10.21."""

  def __init__(self, static_image_mode=False, model_complexity=1, smooth_landmarks=True,
               enable_segmentation=False, smooth_segmentation=True,
               refine_face_landmarks=False, min_detection_confidence=0.5,
               min_tracking_confidence=0.5):
    super().__init__(static_image_mode)
    if model_complexity not in (0, 1, 2):
      raise ValueError("model_complexity must be 0, 1 or 2.")
    if model_complexity != 1:
      _base.warn_once("holistic_mc", "The Tasks HolisticLandmarker has one model; "
                      "model_complexity is ignored.")
    self._seg = bool(enable_segmentation)
    self._keep = None if refine_face_landmarks else 468
    self._det = float(min_detection_confidence)
    self._trk = float(min_tracking_confidence)
    self._used = False
    self._shape = None
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    V = mp.tasks.vision
    return V.HolisticLandmarker.create_from_options(V.HolisticLandmarkerOptions(
        base_options=_base.base_options("holistic_landmarker.task"),
        running_mode=self._running_mode,
        min_face_detection_confidence=self._det,
        min_pose_detection_confidence=self._det,
        min_face_presence_confidence=self._trk,
        min_pose_presence_confidence=self._trk,
        min_hand_landmarks_confidence=self._trk,
        output_pose_segmentation_masks=self._seg))

  def process(self, image):
    # The Tasks holistic graph smooths the segmentation mask between calls even
    # in IMAGE mode, and fails when the image size changes. The old static mode
    # treated every image on its own, so the graph is rebuilt between images.
    if self._static and self._seg:
      if self._used:
        self.reset()
      self._used = True
    elif self._seg and getattr(image, "shape", None) is not None:
      if self._shape is not None and image.shape[:2] != self._shape:
        self.reset()
      self._shape = image.shape[:2]
    r = self._run(_base.to_mp_image(image), "detect", "detect_for_video")

    def nl(points, keep=None):
      return _types.NormalizedLandmarkList.from_tasks(points, keep) if points else None

    face = None
    if r.face_landmarks:
      face = _types.NormalizedLandmarkList(
          _types.NormalizedLandmark(p.x, p.y, p.z) for p in r.face_landmarks[: self._keep])
    mask = _base.mask_to_array(r.segmentation_mask) if self._seg else None
    return _Result(
        (_types.NormalizedLandmarkList.from_tasks(r.pose_landmarks, presence=False) if r.pose_landmarks else None),
        _types.LandmarkList.from_tasks(r.pose_world_landmarks, presence=False) if r.pose_world_landmarks else None,
        nl(r.left_hand_landmarks), nl(r.right_hand_landmarks), face, mask)
