# Changelog

## Unreleased

- Added experimental face recovery for static Holistic images. Set
  `MP_SOLUTIONS_COMPAT_HOLISTIC_FACE_RECOVERY=1` to retry missing faces using
  pose landmarks. Requires OpenCV and may download additional face models.

## 0.3.0

- Added optional parallel inference for batches of independent photos with
  Holistic Lite, Full, and Heavy. Enable it with `MP_SOLUTIONS_COMPAT_HOLISTIC_HYBRID=1`.
  Heavy selectively retries photos to reduce hand detection errors caused by
  wrist visibility carried over from previous photos.
- Holistic can now return segmentation masks through Pose when MediaPipe
  lacks a native Holistic mask option. Video masks may differ during motion.

## 0.2.2

- With `drawing_fixes=True`, non-finite coordinates and missing endpoints in
  `draw_detection` and `draw_landmarks` are skipped instead of crashing or
  drawing at `(0, 0)`. Default legacy behavior is unchanged.
- Model SHA-256 verification now tracks each resolved path with its
  `(mtime_ns, size)` fingerprint, never caches `.part` files, and re-verifies
  models accepted under `MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS=1` once disabled.
  Bundle caches use the same fingerprint helper.
- FlatBuffers rewriting validates offsets, vtable bounds, and vector/string
  lengths before reading and raises `ValueError` for malformed inputs.
- Shared `validate_choice` helper validates `model_selection` in
  `FaceDetection` and `SelfieSegmentation` as well as `model_complexity`,
  accepting Python and NumPy integers and rejecting booleans and floats.
- Models loaded from non-ASCII paths now share their `BaseOptions` buffer
  across live instances and release it once all instances close.
- All-zero blank float images no longer emit the `0..1` scaling warning.
- Holistic warns once when an entire logical confidence option group is
  unavailable in the installed MediaPipe version, without warning when another
  alias in the group is supported.
- Clarified `MP_SOLUTIONS_COMPAT_AUTO=0` import ordering for protobuf JSON
  helpers and added an `np.clip` example for float interpolation overshoot.

## 0.2.1

- Hands Lite and Holistic reuse prepared models across resets and share
  buffers between live instances using the same model files.
- **Breaking for out-of-range float arrays:** images with non-finite values
  or values outside 0 to 255 now raise `ValueError`. If float pipelines have
  interpolation overshoot (for example, `cv2.resize(..., interpolation=cv2.INTER_CUBIC)`),
  clip before calling `.process()`: `rgb = np.clip(rgb, 0, 255).astype(np.uint8)`.
  Model complexity accepts integer indices and rejects booleans and floats.
- Fixed a race during startup hook removal. Empty `MP_SOLUTIONS_COMPAT_AUTO`
  disables the hook, and the handedness setting ignores surrounding whitespace.
- Protobuf JSON helpers honor positional arguments for compatibility results.
- Improved Lite model alignment and metadata handling. Unsupported model
  fields now raise an error before inference.
- Holistic reports an error when the installed MediaPipe version cannot
  provide requested segmentation masks.

## 0.2.0

- `Hands(model_complexity=0)` now uses Lite models for both palm detection
  and hand landmarks. The default remains Full.
- Holistic now selects Lite, Full, or Heavy pose landmarks with
  `model_complexity=0`, `1`, or `2`. The default now runs Full. Use `0` to
  retain the pose model from 0.1.x.
- Holistic clears tracking state between independent images in static mode.
- Offline deployments using Hands Lite, Holistic Full, or Holistic Heavy
  need to cache the additional model files before going offline.

## 0.1.1

- Drawing helpers now create default drawing styles per call. User-provided
  `DrawingSpec` instances remain mutable.
- Passing `connection_drawing_spec=None` to `draw_landmarks` now suppresses connections.
- Preserve native MediaPipe framework and format modules when installing missing aliases.

## 0.1.0

Settings (off by default, so old behavior is kept): `drawing_fixes` and
`scale_float_images`, alongside the existing `legacy_handedness`.

Fixes:
- On/off environment variables treated "0" as on; `MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS=0` skipped the hash check.
- Cached model files are now hash-checked once per run.
- Model files under non-ASCII folders load on Windows.
- Assigning `visibility` or `presence` now sets `HasField`; `ClearField` added.
- Empty landmark lists are truthy and have no `len()`, as protobuf messages were.
- `MessageToDict` honors `preserving_proto_field_name`, works when imported before mediapipe, and `MessageToJson` honors `indent` and `sort_keys`.
- `LocationData.to_dict()` reports the real format.
- `draw_landmarks` accepts generators.
- Drawing on 2-D images and processing empty images raise clearer errors that still match the old exception types.
- Holistic checks the image before changing its state.
- The Windows test run no longer needs symlink rights.


- Hands, Pose, FaceMesh, FaceDetection, SelfieSegmentation, and Holistic on the Tasks API.
- drawing_utils and drawing_styles from MediaPipe 0.10.21, working on plain landmark lists.
- Requires mediapipe 0.10.33 or later (0.10.30 to 0.10.32 crash in full-range face detection, lack Holistic, and can hang on exit).
- Startup hook so `import mediapipe` alone brings back `mediapipe.solutions`.
- Old handedness labels kept by default; `MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks` to switch.
- `MessageToDict` and `landmark_pb2` work with the new result objects.
- Tested against saved mediapipe 0.10.21 output on Linux, Windows, and macOS, Python 3.10 to 3.14, with mediapipe 0.10.33, 0.10.35, and 1.0.1 through 1.5.0.
- Code style: Google Python style (2-space indents, as in the MediaPipe files it copies), PEP 257 imperative docstrings, American spelling, checked with ruff.
