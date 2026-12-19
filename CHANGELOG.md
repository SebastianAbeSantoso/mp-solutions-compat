# Changelog

## 0.1.0 (unreleased)

- Hands, Pose, FaceMesh, FaceDetection, SelfieSegmentation and Holistic on the Tasks API.
- drawing_utils and drawing_styles from MediaPipe 0.10.21, working on plain landmark lists.
- Startup hook so `import mediapipe` alone brings back `mediapipe.solutions`.
- Old handedness labels kept by default; `MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks` to switch.
- `MessageToDict` and `landmark_pb2` work with the new result objects.
- Tested against saved mediapipe 0.10.21 output on Linux, Windows and macOS, Python 3.10 to 3.14, with mediapipe 1.4 and 1.5.
