# mp-solutions-compat

[Installation](#installation) · [Usage](#usage) · [Supported APIs](#supported-apis) · [Flags](#flags) · [Offline use](#offline-use) · [Limitations](#limitations) · [Changelog](https://github.com/SebastianAbeSantoso/mp-solutions-compat/blob/main/CHANGELOG.md)

`mp-solutions-compat` provides the legacy `mediapipe.solutions` interface on
MediaPipe 0.10.33 and later. Existing Python applications can keep their
`mp.solutions` imports and `.process()` calls while using MediaPipe Tasks for inference.

## Installation

```bash
python -m pip install mp-solutions-compat
```

Requires Python 3.9 or later and a compatible MediaPipe wheel for your platform.
Pip installs MediaPipe and NumPy automatically. The test matrix covers Python
3.10–3.14 on Linux, macOS, and Windows.

Restart any running Python interpreter or notebook kernel after installation
to activate the import hook.

On headless Debian or Ubuntu systems, MediaPipe 1.x also requires EGL and OpenGL ES:

```bash
sudo apt-get install libegl1 libgles2
```

## Usage

The following example reads `hand.jpg` and prints the normalized coordinates
of each detected index fingertip. It uses OpenCV for image loading
(`python -m pip install opencv-python`).

```python
import cv2
import mediapipe as mp

image = cv2.imread("hand.jpg")
if image is None:
    raise OSError("Cannot read hand.jpg")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
mp_hands = mp.solutions.hands

with mp_hands.Hands(static_image_mode=True) as hands:
    results = hands.process(rgb)
    for hand in results.multi_hand_landmarks or []:
        tip = hand.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        print(tip.x, tip.y)
```

The first use of each solution downloads its model. For deployments without
network access, see [Offline use](#offline-use).

## Supported APIs

| Interface under `mp.solutions` | MediaPipe Tasks implementation |
| --- | --- |
| `hands.Hands` | `HandLandmarker` |
| `pose.Pose` | `PoseLandmarker` (lite, full, heavy) |
| `face_mesh.FaceMesh` | `FaceLandmarker` (468 landmarks by default, 478 with `refine_landmarks=True`) |
| `face_detection.FaceDetection` | `FaceDetector` (short or full range) |
| `selfie_segmentation.SelfieSegmentation` | `ImageSegmenter` (general or landscape) |
| `holistic.Holistic` | `HolisticLandmarker` |

The package also provides `drawing_utils` and `drawing_styles`, plus aliases for
`mediapipe.python.solutions` and `mediapipe.framework.formats.landmark_pb2`.
Use RGB images for inference and BGR images for the drawing helpers.

## Flags

Set environment variables before starting Python. The defaults preserve
legacy behavior.

| Environment variable | Effect |
| --- | --- |
| `MP_SOLUTIONS_COMPAT_AUTO=0` | Disable the startup hook. Import `mp_solutions_compat` before `mediapipe` to activate compatibility explicitly. |
| `MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks` | Use Tasks handedness labels instead of the mirrored selfie convention. |
| `MP_SOLUTIONS_COMPAT_DRAWING_FIXES=1` | Clip partially visible drawing elements at image boundaries. |
| `MP_SOLUTIONS_COMPAT_SCALE_FLOAT_IMAGES=1` | Scale float images in the range 0–1 to 0–255 before inference. |
| `MP_SOLUTIONS_COMPAT_MODELS` | Set the directory for downloaded or preloaded models. |
| `MP_SOLUTIONS_COMPAT_OFFLINE=1` | Load models from disk only. |
| `MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS=1` | Accept files whose SHA-256 differs from the expected value. Use only with independently verified models. |

The three behavior settings can also be configured in Python before
creating a solution. The example below shows their defaults.

```python
from mp_solutions_compat import config

config.legacy_handedness = True
config.drawing_fixes = False
config.scale_float_images = False
```

## Offline use

1. On a connected machine, run each required solution with the model options
   used in deployment.
2. Copy the model cache to the target machine. The default location is
   `~/.cache/mp_solutions_compat` or `$XDG_CACHE_HOME/mp_solutions_compat`
   when `XDG_CACHE_HOME` is set.
3. Set `MP_SOLUTIONS_COMPAT_MODELS` to the copied directory and
   `MP_SOLUTIONS_COMPAT_OFFLINE=1` before starting Python.

The package checks each model's SHA-256 once per process. In offline mode,
a missing model raises `FileNotFoundError` with the expected filename and download URL.

## Limitations

- Detection counts and landmark positions can differ from MediaPipe 0.10.21,
  especially near confidence thresholds. Holistic can miss small faces or
  fast-moving hands.
- Hands uses the full model even with `model_complexity=0`. Holistic uses a
  single model for all supported complexity values.
- Pose and Holistic cannot disable landmark or segmentation smoothing in video mode.
- Objectron is unsupported.

For new applications, see the [MediaPipe Tasks Python guide](https://ai.google.dev/edge/mediapipe/solutions/setup_python).

## License

Licensed under the [Apache License 2.0](https://github.com/SebastianAbeSantoso/mp-solutions-compat/blob/main/LICENSE).
Includes code from MediaPipe. See [NOTICE](https://github.com/SebastianAbeSantoso/mp-solutions-compat/blob/main/NOTICE)
for attribution.

This independent project is not affiliated with or endorsed by Google.
