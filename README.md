# mp-solutions-compat

**Unofficial.** Brings back `mediapipe.solutions` (Hands, Pose, Face Mesh, Face
Detection, Selfie Segmentation, Holistic, and the drawing helpers) on MediaPipe
0.10.33 and later, so old scripts run on new Python versions without edits.
Tested with mediapipe 0.10.33, 0.10.35, and 1.0.1 through 1.5.0.

Not made by, endorsed by or affiliated with Google.

## Why

MediaPipe 0.10.30 (December 2025) removed the Solutions API from the Python
package. Every tutorial that starts with `mp.solutions.hands.Hands()` now fails
with `AttributeError: module 'mediapipe' has no attribute 'solutions'`. The only
fixes were to rewrite the code for the Tasks API or to pin `mediapipe==0.10.21`,
which has no wheels for Python 3.13 or later.

This package rebuilds the old API on top of the Tasks API that MediaPipe still
ships. It needs mediapipe 0.10.33 or later, and `pip install` upgrades an older
one. On 0.10.30 to 0.10.32, the first releases without Solutions, the
full-range face detection model crashes, Holistic is missing from the Python
Tasks API, and Python can hang on exit, none of which the shim can work around.

## Install

```bash
pip install mp-solutions-compat
```

That's it. Your existing code keeps working:

```python
import cv2
import mediapipe as mp

with mp.solutions.hands.Hands(static_image_mode=True) as hands:
    results = hands.process(cv2.cvtColor(cv2.imread("hand.jpg"), cv2.COLOR_BGR2RGB))
    for hand in results.multi_hand_landmarks or []:
        print(hand.landmark[mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP])
```

A small startup hook adds `mediapipe.solutions` when `mediapipe` is imported.
If you turn it off (`MP_SOLUTIONS_COMPAT_AUTO=0`), add `import mp_solutions_compat`
before `import mediapipe`.

On headless Linux, mediapipe 1.x needs `libegl1` and `libgles2`
(`sudo apt-get install libegl1 libgles2`).

## What's supported

| Old API | Built on | Notes |
|---|---|---|
| `hands.Hands` | `HandLandmarker` | `model_complexity=0` uses the full model (warns once) |
| `pose.Pose` | `PoseLandmarker` lite / full / heavy | `smooth_landmarks=False` not available |
| `face_mesh.FaceMesh` | `FaceLandmarker` | `refine_landmarks=False` gives 468 points as before |
| `face_detection.FaceDetection` | `FaceDetector` short / full range | |
| `selfie_segmentation.SelfieSegmentation` | `ImageSegmenter` (selfie models) | |
| `holistic.Holistic` | `HolisticLandmarker` | one model, `model_complexity` ignored |
| `drawing_utils`, `drawing_styles` | copied from MediaPipe 0.10.21 | also accept plain landmark lists |
| `mediapipe.python.solutions`, `mediapipe.framework.formats.landmark_pb2` | aliases | for older import styles |
| `objectron` | not supported | no Tasks replacement |

Results have the same field names and shapes as before:
`multi_hand_landmarks[i].landmark[j].x`, `multi_handedness[i].classification[0].label`,
`detection.location_data.relative_bounding_box`, `segmentation_mask` as a
float32 HxW array, `HasField("visibility")`, and `MessageToDict` works on them.

## How close are the results?

The test suite compares the shim with results saved from mediapipe 0.10.21 on
MediaPipe's own test photos and on short videos:

- Hands, Pose, and Face Mesh: same number of detections, mean landmark difference
  under 1.5% of image width; every handedness label matches.
- Video mode: 30-frame runs differ by at most 0.012 of image width.
- Speed per frame is about the same as 0.10.21.
- CI runs the full suite on Linux, Windows, and macOS with Python 3.10 to 3.14,
  and again every week to catch new mediapipe releases.

Known differences, because the Tasks models are not identical to the old graphs:

- Detection near the threshold can differ (the old Hands found a hand in folded
  arms that the Tasks model doesn't).
- Holistic misses small faces in full-body shots, and may see a pose in
  non-human photos.
- Handedness: the old API labeled hands as if the image were a mirrored
  selfie. The shim keeps the old labels; see Settings below.

## Settings: old behavior by default, fixes you can turn on

By default the shim copies mediapipe 0.10.21, quirks included, so existing
scripts behave the same. Fixes that would change what old code sees are off
until you turn them on, with an environment variable or in code before you
create a solution:

```python
import mp_solutions_compat
mp_solutions_compat.config.drawing_fixes = True
```

| Setting | Default (old behavior) | When turned on | Environment variable |
|---|---|---|---|
| `legacy_handedness` | `True`: hands labeled as in a mirrored selfie, so a right hand in a normal photo is "Left" | `False`: the person's real hand, as the Tasks API reports it | `MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks` |
| `drawing_fixes` | `False`: `draw_landmarks` drops points outside the image, and `draw_detection` leaves a stray mark at the top-left corner for points or boxes outside it | `True`: points, lines, and boxes partly outside the image are drawn, clipped at the edge | `MP_SOLUTIONS_COMPAT_DRAWING_FIXES=1` |
| `scale_float_images` | `False`: float images are read as 0 to 255; a 0 to 1 float image comes out almost black, with a warning | `True`: float images with values up to 1 are multiplied by 255 first | `MP_SOLUTIONS_COMPAT_SCALE_FLOAT_IMAGES=1` |

On/off variables accept `1`, `true`, `yes`, or `on`; `0`, `false`, `no`, and
`off` mean off. Other variables: `MP_SOLUTIONS_COMPAT_AUTO=0` turns off the
startup hook, and the model variables are below.

Fixed without a setting, because the old behavior only ever crashed or gave
wrong data: setting `landmark.visibility` now makes `HasField("visibility")`
true, `MessageToDict` honors `preserving_proto_field_name` and works even when
imported before `mediapipe`, a 2-D image passed to drawing raises an error that
is both `ValueError` and `IndexError` (the old code raised `IndexError`), an
empty image raises an error that is both `ValueError` and `RuntimeError`, and
model files under a folder with non-ASCII characters load on Windows.

Not fixed, because they come from the Tasks models and need the Tasks API
itself: `smooth_landmarks=False` and `smooth_segmentation=False` (both warn),
Holistic losing fast-moving hands, and drawing colors assuming BGR images.

## Models

Models download once from MediaPipe's model storage to
`~/.cache/mp_solutions_compat` and are checked against a SHA-256.

- `MP_SOLUTIONS_COMPAT_MODELS=/some/dir` uses another folder.
- `MP_SOLUTIONS_COMPAT_OFFLINE=1` never downloads.
- Cached files are checked against their SHA-256 once per run, so a damaged
  download is caught.
- `MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS=1` accepts a newer model if Google
  updates one.

## Development and releases

GitHub Actions runs on every push and pull request: a lint check, a build that
checks the package metadata and installs the wheel, the oldest supported
mediapipe (0.10.33), and the full tests on Linux, Windows, and macOS with Python
3.10 to 3.14. It runs again every Monday to catch new mediapipe releases.

Publishing to PyPI happens only when a GitHub release is published, through
PyPI trusted publishing (no stored token). The steps are at the top of
`.github/workflows/release.yml`.

To regenerate the saved 0.10.21 results, run `scripts/record_golden.py` with
mediapipe 0.10.21 on Python 3.12 or older.

## Migrating properly

This package is a bridge. For new code, the Tasks API is the supported path:
see MediaPipe's Python guides for the Hand, Pose, Face, and Holistic landmarkers.

## License

Apache-2.0. Includes code from MediaPipe (Apache-2.0); see NOTICE.
