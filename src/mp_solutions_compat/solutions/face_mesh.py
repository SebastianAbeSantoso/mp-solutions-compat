# Copyright 2026 The mp-solutions-compat authors. Apache-2.0.
"""mp.solutions.face_mesh on top of the Tasks FaceLandmarker."""
from mp_solutions_compat import _base, _types
from mp_solutions_compat.solutions.face_mesh_connections import *  # noqa: F401,F403

FACEMESH_NUM_LANDMARKS = 468
FACEMESH_NUM_LANDMARKS_WITH_IRISES = 478

_Result = _base.make_result("SolutionOutputs", ["multi_face_landmarks"])


class FaceMesh(_base.SolutionBase):
  """MediaPipe Face Mesh, same arguments and results as mediapipe 0.10.21.

  The Tasks model always finds the 10 iris points; with refine_landmarks=False
  they are dropped so each face has 468 landmarks, as before.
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
    V = mp.tasks.vision
    return V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(
        base_options=_base.base_options("face_landmarker.task"),
        running_mode=self._running_mode,
        num_faces=self._num,
        min_face_detection_confidence=self._det,
        min_face_presence_confidence=self._trk,
        min_tracking_confidence=self._trk))

  def process(self, image):
    r = self._run(_base.to_mp_image(image), "detect", "detect_for_video")
    if not r.face_landmarks:
      return _Result(None)
    # Old face mesh landmarks carried no visibility or presence.
    return _Result([_types.NormalizedLandmarkList(
        _types.NormalizedLandmark(p.x, p.y, p.z) for p in face[: self._keep])
        for face in r.face_landmarks])
