# mp-solutions-compat

[Installation](#installation) · [Usage](#usage) · [Supported APIs](#supported-apis) · [Model complexity](#model-complexity) · [Face recovery](#recovering-missing-faces) · [Flags](#flags) · [Offline use](#offline-use) · [Limitations](#limitations) · [Changelog](https://github.com/SebastianAbeSantoso/mp-solutions-compat/blob/main/CHANGELOG.md)

`mp-solutions-compat` provides the legacy `mediapipe.solutions` interface on
MediaPipe 0.10.33 and later. Existing Python applications can keep their
`mp.solutions` imports and `.process()` calls while using MediaPipe Tasks for inference.

## Installation

```bash
python -m pip install mp-solutions-compat
```

Requires Python 3.9 or later and a compatible MediaPipe wheel for your platform.
Pip installs MediaPipe, NumPy, and FlatBuffers automatically. The test matrix
covers Python 3.10–3.14 on Linux, macOS, and Windows.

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

Each solution downloads the required models on first use. For deployments
without network access, see [Offline use](#offline-use).

## Supported APIs

| Interface under `mp.solutions` | MediaPipe Tasks implementation |
| --- | --- |
| `hands.Hands` | `HandLandmarker` |
| `pose.Pose` | `PoseLandmarker` |
| `face_mesh.FaceMesh` | `FaceLandmarker` (468 landmarks by default, 478 with `refine_landmarks=True`) |
| `face_detection.FaceDetection` | `FaceDetector` (short or full range) |
| `selfie_segmentation.SelfieSegmentation` | `ImageSegmenter` (general or landscape) |
| `holistic.Holistic` | `HolisticLandmarker` |

The package also provides `drawing_utils` and `drawing_styles`, plus aliases for
`mediapipe.python.solutions` and `mediapipe.framework.formats.landmark_pb2`.
Use RGB images for inference and BGR images for the drawing helpers.
For inference, pass an `H x W x 3` NumPy array, preferably `uint8`. Other
integer and floating-point arrays must contain finite values from 0 to 255.
Convert signed or high-bit-depth images to that range before calling
`.process()`. For floats in [0, 1], see the [scaling flag](#flags).
For float arrays with slight interpolation overshoot (for example,
`cv2.resize(..., interpolation=cv2.INTER_CUBIC)`), clip first:
`rgb = np.clip(rgb, 0, 255).astype(np.uint8)`.

## Model complexity

Pass `model_complexity` when creating a solution, for example
`mp.solutions.hands.Hands(model_complexity=0)`.

| Solution | `0` | `1` (default) | `2` |
| --- | --- | --- | --- |
| Hands | Lite | Full | Unsupported |
| Pose | Lite | Full | Heavy |
| Holistic | Lite | Full | Heavy |

Hands Lite uses both the Lite palm detector and the Lite hand landmark model.
Holistic keeps its own pose detector, face model, and hand models at every
level. Only the pose landmark model changes. Set `model_complexity=0` to
keep the pose model used by Holistic in 0.1.x.

Use `static_image_mode=True` for independent photos. By default, Holistic
rebuilds its graph between photos to clear tracking state. For batches of
photos, set `MP_SOLUTIONS_COMPAT_HOLISTIC_HYBRID=1` to run Pose and Holistic
in parallel. This experimental mode uses Pose for body landmarks and masks
and Holistic for hands and faces. With Heavy (`model_complexity=2`), it
retries a photo once with a fresh Holistic graph when wrist visibility
suggests the previous photo may affect hand detection. Parallel processing
uses more memory and may still change hand detections. Video mode is unchanged.

If MediaPipe lacks a Holistic mask option, `enable_segmentation=True` uses
a separate Pose task with the same detector and landmark models. No extra
model download is required. In video mode, Pose tracks independently, so
masks can differ from native Holistic masks, especially during movement.

### Recovering missing faces

For static photos where Holistic detects a pose but misses the face, enable
experimental face recovery before creating the solution. This requires
OpenCV (`opencv-python` or `opencv-python-headless`).

```python
import cv2
import mediapipe as mp
from mp_solutions_compat import config

image = cv2.imread("person.jpg")
if image is None:
    raise OSError("Cannot read person.jpg")
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
config.holistic_face_recovery = True
with mp.solutions.holistic.Holistic(static_image_mode=True) as holistic:
    result = holistic.process(rgb_image)
    if result.face_landmarks:
        print(result.face_landmarks.landmark[1])
```

Recovery uses the nose and ears to crop the head at several scales. For
profiles it tries a full-range face detector first, then rotated crops.
It can add up to six passes and may return an incorrect face, especially
with occlusion or multiple people. Existing face detections and video mode
are unchanged. The option works with or without hybrid processing.

## Flags

Set environment variables before starting Python. The defaults preserve
legacy behavior.

| Environment variable | Effect |
| --- | --- |
| `MP_SOLUTIONS_COMPAT_AUTO=0` | Disable the startup hook. Import `mp_solutions_compat` before `mediapipe` (and before `from google.protobuf.json_format import MessageToDict` or `MessageToJson`) to activate compatibility explicitly. |
| `MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks` | Use Tasks handedness labels instead of the mirrored selfie convention. |
| `MP_SOLUTIONS_COMPAT_DRAWING_FIXES=1` | Clip partially visible drawing elements at image boundaries. |
| `MP_SOLUTIONS_COMPAT_SCALE_FLOAT_IMAGES=1` | Scale float images in the range 0–1 to 0–255 before inference. |
| `MP_SOLUTIONS_COMPAT_HOLISTIC_HYBRID=1` | Enable parallel processing for static Holistic Lite, Full, and Heavy. |
| `MP_SOLUTIONS_COMPAT_HOLISTIC_FACE_RECOVERY=1` | Retry missing faces in static Holistic images using pose landmarks. |
| `MP_SOLUTIONS_COMPAT_MODELS` | Set the directory for downloaded or preloaded models. |
| `MP_SOLUTIONS_COMPAT_OFFLINE=1` | Load models from disk only. |
| `MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS=1` | Accept files whose SHA-256 differs from the expected value. Use only with independently verified models. |

The behavior settings can also be configured in Python before
creating a solution. The example below shows their defaults.

```python
from mp_solutions_compat import config

config.legacy_handedness = True
config.drawing_fixes = False
config.scale_float_images = False
config.holistic_hybrid = False
config.holistic_face_recovery = False
```

## Offline use

1. On a connected machine, run each required solution with the model options
   used in deployment.
2. Copy the model cache to the target machine. The default location is
   `~/.cache/mp_solutions_compat` or `$XDG_CACHE_HOME/mp_solutions_compat`
   when `XDG_CACHE_HOME` is set.
3. Set `MP_SOLUTIONS_COMPAT_MODELS` to the copied directory and
   `MP_SOLUTIONS_COMPAT_OFFLINE=1` before starting Python.

The package checks each model's SHA-256 once per file version per process. In offline mode,
a missing model raises `FileNotFoundError` with the expected filename and download URL.

When upgrading from 0.1.x, refresh the cache before going offline. Hands Lite
requires `palm_detection_lite.tflite` and `hand_landmark_lite.tflite`. Holistic
requires `holistic_landmarker.task` and, for Full or Heavy, the corresponding
`pose_landmarker_full.task` or `pose_landmarker_heavy.task`.

Face recovery loads models on demand. Cache both `face_landmarker.task` and
`blaze_face_full_range.tflite` before going offline by initializing
`FaceMesh()` and `FaceDetection(model_selection=1)` while connected.

## Limitations

- Detection counts and landmark positions can differ from MediaPipe 0.10.21,
  especially near confidence thresholds. Holistic can miss small faces or
  fast-moving hands.
- Model choice affects accuracy. In tests against 0.10.21, Hands Lite
  reversed the handedness label on a folded-arm portrait. Holistic Lite and
  Heavy detected a pose in a cat photo and an extra hand in the portrait.
  Full matched the reference on both Holistic examples.
- Pose and Holistic cannot disable landmark or segmentation smoothing in video mode.
- Objectron is unsupported.

For new applications, see the [MediaPipe Tasks Python guide](https://ai.google.dev/edge/mediapipe/solutions/setup_python).

## License

Licensed under the [Apache License 2.0](https://github.com/SebastianAbeSantoso/mp-solutions-compat/blob/main/LICENSE).
Includes code from MediaPipe. See [NOTICE](https://github.com/SebastianAbeSantoso/mp-solutions-compat/blob/main/NOTICE)
for attribution.

This independent project is not affiliated with or endorsed by Google.
