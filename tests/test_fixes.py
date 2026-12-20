# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for bugs found in review, and for the opt-in fixes in config."""
import gc
import hashlib
import inspect
import json
import os
import pathlib
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import mp_solutions_compat
from mp_solutions_compat import _base, _bundles, _models, _types, config

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def flags():
  saved = (config.legacy_handedness, config.drawing_fixes, config.scale_float_images)
  yield config
  config.legacy_handedness, config.drawing_fixes, config.scale_float_images = saved


@pytest.mark.parametrize("value,expected", [
    ("0", False), ("false", False), ("No", False), ("off", False), ("", False),
    ("1", True), ("true", True), ("yes", True)])
def test_env_flag_parsing(monkeypatch, value, expected):
  monkeypatch.setenv("MP_TEST_FLAG", value)
  assert config.env_flag("MP_TEST_FLAG") is expected


def test_offline_zero_does_not_block_cached_models(monkeypatch, tmp_path):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "0")
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setattr(_models, "MODELS", {"x.task": ("x", "0" * 64)})
  monkeypatch.setattr(_models.urllib.request, "urlopen", _fake_urlopen(b"model bytes"))
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", "1")
  assert pathlib.Path(_models.model_path("x.task")).read_bytes() == b"model bytes"


def test_allow_new_models_zero_still_checks_hash(monkeypatch, tmp_path):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "0")
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", "0")
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setattr(_models, "MODELS", {"x.task": ("x", "0" * 64)})
  monkeypatch.setattr(_models.urllib.request, "urlopen", _fake_urlopen(b"tampered"))
  with pytest.raises(RuntimeError, match="SHA-256"):
    _models.model_path("x.task")
  assert not (tmp_path / "x.task").exists()


def test_cached_model_hash_is_checked(monkeypatch, tmp_path):
  monkeypatch.delenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", raising=False)
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setattr(_models, "MODELS", {"y.task": ("y", "0" * 64)})
  (tmp_path / "y.task").write_bytes(b"damaged")
  with pytest.raises(RuntimeError, match="damaged"):
    _models.model_path("y.task")


def _fake_urlopen(payload):
  import io

  class _Response(io.BytesIO):
    def __enter__(self):
      return self

    def __exit__(self, *exc):
      self.close()

  return lambda url, timeout=None: _Response(payload)


def test_hasfield_after_assignment():
  lm = _types.NormalizedLandmark(0.1, 0.2, 0.3)
  assert not lm.HasField("visibility")
  lm.visibility = 0.0
  assert lm.HasField("visibility")
  assert "visibility" in lm.to_dict()
  lm.ClearField("visibility")
  assert not lm.HasField("visibility")


def test_empty_landmark_list_is_truthy_like_protobuf():
  assert bool(_types.NormalizedLandmarkList())
  with pytest.raises(TypeError):
    len(_types.NormalizedLandmarkList())


def test_preserving_proto_field_name():
  det = _types.Detection(0.9, _types.LocationData(_types.RelativeBoundingBox(0.1, 0.1, 0.2, 0.2)))
  assert "label_id" in det.to_dict(preserving_proto_field_name=True)
  assert "labelId" in det.to_dict()
  assert "location_data" in mp_solutions_compat.message_to_dict(det, preserving_proto_field_name=True)


def test_location_data_format_name():
  loc = _types.LocationData()
  loc.format = _types.LocationData.BOUNDING_BOX
  assert loc.to_dict()["format"] == "BOUNDING_BOX"


def test_message_to_dict_imported_before_mediapipe(tmp_path):
  pytest.importorskip("google.protobuf")
  code = (
      "from google.protobuf.json_format import MessageToDict, MessageToJson\n"
      "import mediapipe as mp\n"
      "from mp_solutions_compat import _types\n"
      "c = _types.ClassificationList([_types.Classification(index=1, score=0.5, label='Right')])\n"
      "print(MessageToDict(c)['classification'][0]['label'])\n"
      "print(MessageToJson(c, sort_keys=True, indent=None))\n")
  r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
  assert r.returncode == 0, r.stderr[-1500:]
  lines = r.stdout.strip().splitlines()
  assert lines[0] == "Right"
  assert json.loads(lines[1])["classification"][0]["label"] == "Right"


def test_empty_image_error_is_value_and_runtime_error():
  with pytest.raises(ValueError):
    _base.to_mp_image(np.zeros((0, 0, 3), np.uint8))
  with pytest.raises(RuntimeError):
    _base.to_mp_image(np.zeros((0, 5, 3), np.uint8))


def test_float_images(flags):
  img = np.full((4, 4, 3), 0.5, np.float32)
  flags.scale_float_images = False
  with pytest.warns(UserWarning, match="almost black"):
    out = _base.to_mp_image(img)
  assert out.numpy_view().max() == 0
  flags.scale_float_images = True
  assert _base.to_mp_image(img).numpy_view().max() == 127
  assert _base.to_mp_image(np.full((4, 4, 3), 200.0, np.float32)).numpy_view().max() == 200


@pytest.mark.parametrize("value,dtype", [
    (30000, np.uint16), (-1, np.int16), (np.nan, np.float32),
    (np.inf, np.float32), (-np.inf, np.float64),
])
def test_invalid_pixel_values_are_rejected_without_clipping(value, dtype):
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    with pytest.raises(ValueError, match="finite"):
      _base.to_mp_image(np.full((3, 4, 3), value, dtype))


def test_float_scaling_requires_nonnegative_pixels(flags):
  flags.scale_float_images = True
  with pytest.raises(ValueError, match="0 to 255"):
    _base.to_mp_image(np.array([[[-1., 0., 1.]]], np.float32))
  rgb = np.array([[[0, 123, 255]]], np.uint16)
  mp_image = _base.to_mp_image(rgb)
  np.testing.assert_array_equal(mp_image.numpy_view(), rgb)


def test_draw_landmarks_accepts_generator():
  import mediapipe as mp
  img = np.zeros((50, 50, 3), np.uint8)
  points = (_types.NormalizedLandmark(0.2 * i, 0.5) for i in range(1, 4))
  mp.solutions.drawing_utils.draw_landmarks(img, points, [(0, 1), (1, 2)])
  assert img.any()


def test_draw_on_grayscale_raises_value_and_index_error():
  import mediapipe as mp
  lst = _types.NormalizedLandmarkList([_types.NormalizedLandmark(0.5, 0.5)])
  for exc in (ValueError, IndexError):
    with pytest.raises(exc):
      mp.solutions.drawing_utils.draw_landmarks(np.zeros((10, 10), np.uint8), lst)


def _detection_partly_outside():
  box = _types.RelativeBoundingBox(-0.1, 0.2, 0.5, 0.5)
  return _types.Detection(0.9, _types.LocationData(box, [_types.RelativeKeypoint(1.2, 0.5)]))


def test_drawing_fixes_off_keeps_old_behavior(flags):
  import mediapipe as mp
  flags.drawing_fixes = False
  canvas = np.zeros((100, 100, 3), np.uint8)
  mp.solutions.drawing_utils.draw_detection(canvas, _detection_partly_outside())
  assert canvas[:3, :3].any()  # the old stray mark at the top-left corner


def test_drawing_fixes_on(flags):
  import mediapipe as mp
  flags.drawing_fixes = True
  canvas = np.zeros((100, 100, 3), np.uint8)
  mp.solutions.drawing_utils.draw_detection(canvas, _detection_partly_outside())
  assert not canvas[:3, :3].any()
  assert canvas[20:70, :40].any()  # the box, clipped at the left edge
  canvas = np.zeros((100, 100, 3), np.uint8)
  lst = _types.NormalizedLandmarkList([_types.NormalizedLandmark(-0.2, 0.5),
                                       _types.NormalizedLandmark(0.5, 0.5)])
  mp.solutions.drawing_utils.draw_landmarks(canvas, lst, [(0, 1)])
  assert canvas[50, 5].any()  # the line now reaches the edge


def test_verified_cache_rechecks_overwrite_and_skips_part_files(monkeypatch, tmp_path):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "0")
  good = b"good model bytes"
  digest = hashlib.sha256(good).hexdigest()
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.delenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", raising=False)
  monkeypatch.setattr(_models, "MODELS", {"z.task": ("z", digest)})
  monkeypatch.setattr(_models.urllib.request, "urlopen", _fake_urlopen(good))
  monkeypatch.setattr(_models, "_verified", {})

  target = pathlib.Path(_models.model_path("z.task"))
  resolved = target.resolve()
  assert isinstance(_models._verified, dict)
  assert list(_models._verified) == [resolved]
  assert not any(str(p).endswith(".part") for p in _models._verified)

  # Same-size overwrite with bumped mtime invalidates the cached fingerprint.
  tampered = b"bad! model bytes"
  assert len(tampered) == len(good)
  target.write_bytes(tampered)
  stat = target.stat()
  os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
  with pytest.raises(RuntimeError, match="SHA-256"):
    _models.model_path("z.task")
  assert resolved not in _models._verified

  # Restoring valid bytes updates the single resolved-path entry.
  target.write_bytes(good)
  os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
  _models.model_path("z.task")
  assert list(_models._verified) == [resolved]


def test_repeated_downloads_do_not_leak_part_entries(monkeypatch, tmp_path):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "0")
  payload = b"fresh download"
  digest = hashlib.sha256(payload).hexdigest()
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.delenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", raising=False)
  monkeypatch.setattr(_models, "MODELS", {"d.task": ("d", digest)})
  monkeypatch.setattr(_models.urllib.request, "urlopen", _fake_urlopen(payload))
  monkeypatch.setattr(_models, "_verified", {})

  for _ in range(2):
    target = pathlib.Path(_models.model_path("d.task"))
    assert list(_models._verified) == [target.resolve()]
    assert not any(str(p).endswith(".part") for p in _models._verified)
    target.unlink()


def test_allow_new_models_is_not_cached_as_verified(monkeypatch, tmp_path):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "0")
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setattr(_models, "MODELS", {"n.task": ("n", "0" * 64)})
  monkeypatch.setattr(_models.urllib.request, "urlopen", _fake_urlopen(b"override"))
  monkeypatch.setattr(_models, "_verified", {})

  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", "1")
  target = pathlib.Path(_models.model_path("n.task"))
  assert target.resolve() not in _models._verified
  _models.model_path("n.task")
  assert target.resolve() not in _models._verified

  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", "0")
  with pytest.raises(RuntimeError, match="SHA-256"):
    _models.model_path("n.task")


def test_bundle_cache_invalidates_on_file_fingerprint_change(monkeypatch, tmp_path):
  first = b"first bytes"
  second = b"second bytes!"
  target = tmp_path / "m.task"
  target.write_bytes(first)
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS", "1")
  monkeypatch.setattr(_models, "MODELS", {"m.task": ("m", "0" * 64)})
  monkeypatch.setattr(_models, "_verified", {})

  opt1 = _bundles.model_buffer_options("m.task")
  opt2 = _bundles.model_buffer_options("m.task")
  assert opt1 is opt2
  assert opt1.model_asset_buffer == first

  target.write_bytes(second)
  stat = target.stat()
  os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
  opt3 = _bundles.model_buffer_options("m.task")
  assert opt3 is not opt1
  assert opt3.model_asset_buffer == second
  del opt1, opt2, opt3
  gc.collect()
  assert not any(key[1][0][0] == target.resolve() for key in _bundles._live_options)


def test_blank_float_image_does_not_warn(flags):
  flags.scale_float_images = False
  blank = np.zeros((4, 4, 3), np.float32)
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    mp_image = _base.to_mp_image(blank)
    out = mp_image.numpy_view()
  assert out.dtype == np.uint8 and out.max() == 0


def test_non_ascii_model_path(monkeypatch, tmp_path):
  src = pathlib.Path(_models.model_path("blaze_face_short_range.tflite"))
  folder = tmp_path / "Jos\u00e9_\u65e5\u672c"
  folder.mkdir()
  dst = folder / src.name
  dst.write_bytes(src.read_bytes())
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(folder))
  import mediapipe as mp
  with mp.solutions.face_detection.FaceDetection() as fd1, \
       mp.solutions.face_detection.FaceDetection() as fd2:
    shared = fd1._base_options
    assert shared is fd2._base_options
    assert fd1.process(np.zeros((64, 64, 3), np.uint8)).detections is None
    fd1.reset()
    assert fd1._base_options is shared
  del fd1, fd2, shared
  gc.collect()
  assert not any(key[1][0][0] == dst.resolve() for key in _bundles._live_options)


def test_holistic_validates_before_changing_state():
  import mediapipe as mp
  with mp.solutions.holistic.Holistic(enable_segmentation=True) as h:
    task = h._task
    for bad in (np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8)):
      with pytest.raises(ValueError):
        h.process(bad)
    assert h._task is task and h._image_size is None


@pytest.mark.parametrize("value", ["0", "", "  "])
def test_hook_off_env_respects_false_values(value):
  env = dict(os.environ, MP_SOLUTIONS_COMPAT_AUTO=value)
  r = subprocess.run([sys.executable, "-c", "import mediapipe as mp; print(hasattr(mp, 'solutions'))"],
                     capture_output=True, text=True, env=env, timeout=120)
  assert r.stdout.strip() == "False"


def test_handedness_trims_whitespace():
  env = dict(os.environ, MP_SOLUTIONS_COMPAT_HANDEDNESS=" TASKS ")
  code = "from mp_solutions_compat import config; print(config.legacy_handedness)"
  result = subprocess.run([sys.executable, "-c", code], env=env, check=True,
                          capture_output=True, text=True, timeout=120)
  assert result.stdout.strip() == "False"


def test_positional_field_names_follow_installed_protobuf():
  fmt = pytest.importorskip("google.protobuf.json_format")
  detection = _detection_partly_outside()
  for func in (fmt.MessageToDict, fmt.MessageToJson):
    params = list(inspect.signature(func).parameters.values())
    args = []
    for param in params[1:]:
      if param.name == "preserving_proto_field_name":
        break
      args.append(param.default)
    value = func(detection, *args, True)
    if isinstance(value, str):
      value = json.loads(value)
    assert "label_id" in value and "location_data" in value


def test_concurrent_finder_removal(monkeypatch):
  import _mp_solutions_compat_hook as hook

  class MetaPath(list):
    def remove(self, finder):
      super().remove(finder)  # Simulate the other import finishing first.
      super().remove(finder)

  finder = hook._Finder()
  finder._pending = {"mediapipe"}
  loader = types.SimpleNamespace(exec_module=lambda module: None)
  spec = types.SimpleNamespace(loader=loader)
  other = types.SimpleNamespace(find_spec=lambda *args: spec)
  path = MetaPath([finder, other])
  monkeypatch.setattr(hook, "sys", types.SimpleNamespace(meta_path=path))
  installed = []
  monkeypatch.setattr(hook, "_after_import", lambda name, module: installed.append(name))
  finder.find_spec("mediapipe", None).loader.exec_module(None)
  assert installed == ["mediapipe"]
  assert finder not in path


def test_holistic_rejects_missing_mask_support_in_both_tasks(monkeypatch):
  import mediapipe as mp
  fields = {"base_options": None, "running_mode": None}
  options = types.SimpleNamespace(__dataclass_fields__=fields)
  monkeypatch.setattr(mp.tasks.vision, "HolisticLandmarkerOptions", options)
  monkeypatch.setattr(mp.tasks.vision, "PoseLandmarkerOptions", options)
  monkeypatch.setattr(_base, "base_options", lambda name: None)
  with pytest.raises(RuntimeError, match="segmentation masks"):
    mp.solutions.holistic.Holistic(model_complexity=0, enable_segmentation=True)


def test_holistic_confidence_group_warnings(monkeypatch):
  import mediapipe as mp

  def fake_options(**kwargs):
    return kwargs

  class _FakeLandmarker:
    @staticmethod
    def create_from_options(options):
      return types.SimpleNamespace(close=lambda: None)

  # Only one alias per presence/landmarks pair is present: no warning.
  alias_fields = {
      "base_options": None,
      "running_mode": None,
      "min_face_detection_confidence": None,
      "min_pose_detection_confidence": None,
      "min_face_landmarks_confidence": None,
      "min_pose_landmarks_confidence": None,
      "min_hand_landmarks_confidence": None,
      "output_pose_segmentation_masks": None,
  }
  fake_options.__dataclass_fields__ = alias_fields
  monkeypatch.setattr(mp.tasks.vision, "HolisticLandmarkerOptions", fake_options)
  monkeypatch.setattr(mp.tasks.vision, "HolisticLandmarker", _FakeLandmarker)
  monkeypatch.setattr(_base, "base_options", lambda name: None)
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    with mp.solutions.holistic.Holistic(model_complexity=0):
      pass

  # Missing entire logical groups warns once per group across instantiations.
  monkeypatch.setattr(_base, "_warned", set())
  missing_fields = {
      "base_options": None,
      "running_mode": None,
      "min_face_detection_confidence": None,
      "min_pose_detection_confidence": None,
      "min_pose_presence_confidence": None,
      "output_pose_segmentation_masks": None,
  }
  fake_options.__dataclass_fields__ = missing_fields
  with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter("always")
    for _ in range(2):
      with mp.solutions.holistic.Holistic(model_complexity=0):
        pass
  messages = [str(item.message) for item in captured]
  assert len(messages) == 2
  assert any("face presence/landmarks confidence" in m for m in messages)
  assert any("hand landmarks confidence" in m for m in messages)
