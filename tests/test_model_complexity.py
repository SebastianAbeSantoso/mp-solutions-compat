# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise model selection, legacy output shapes and resets with real images."""
import io
from pathlib import Path
import shutil
import struct
import zipfile
from types import SimpleNamespace

import flatbuffers
from flatbuffers.table import Table
import mediapipe as mp
import numpy as np
import pytest

from mp_solutions_compat import _base, _bundles, _lite_metadata, _models, config


def _rgb(path):
  cv2 = pytest.importorskip("cv2")
  return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize("name", ["palm_detection_lite.tflite", "hand_landmark_lite.tflite"])
def test_missing_lite_asset_reports_download_url(monkeypatch, tmp_path, name):
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "1")
  with pytest.raises(FileNotFoundError) as error:
    _models.model_path(name)
  assert f"https://storage.googleapis.com/mediapipe-assets/{name}" in str(error.value)


@pytest.mark.parametrize("solution", [
    mp.solutions.hands.Hands, mp.solutions.holistic.Holistic, mp.solutions.pose.Pose,
])
def test_complexity_requires_integers(solution):
  for value in (True, False, 1.0, np.bool_(True)):
    with pytest.raises(TypeError, match="model_complexity"):
      solution(model_complexity=value)
  with pytest.raises(ValueError, match="model_complexity"):
    solution(model_complexity=3)


@pytest.mark.parametrize("solution", [
    mp.solutions.face_detection.FaceDetection,
    mp.solutions.selfie_segmentation.SelfieSegmentation,
])
def test_model_selection_requires_integers(solution):
  for value in (True, False, 1.0, np.bool_(True)):
    with pytest.raises(TypeError, match="model_selection"):
      solution(model_selection=value)
  with pytest.raises(ValueError, match="model_selection"):
    solution(model_selection=2)
  with solution(model_selection=np.int64(0)):
    pass


def test_lite_metadata_preserves_signatures_and_alignment():
  builder = flatbuffers.Builder(128)
  description = builder.CreateString("TFLITE_METADATA in a description")
  builder.StartVector(4, 0, 4)
  signatures = builder.EndVector()
  builder.StartObject(8)
  builder.PrependUint32Slot(0, 3, 0)
  builder.PrependUOffsetTRelativeSlot(3, description, 0)
  builder.PrependUOffsetTRelativeSlot(7, signatures, 0)
  builder.Finish(builder.EndObject(), b"TFL3")
  for length in range(16):
    model = bytes(builder.Output()) + bytes(length)
    patched = _lite_metadata.with_normalization(model, 2)
    assert _lite_metadata.with_normalization(memoryview(model), 2) == patched
    assert patched.index(model) % 16 == 0
    root = Table(patched, struct.unpack_from("<I", patched)[0])
    assert root.Offset(18) and root.VectorLen(root.Offset(18)) == 0
    assert root.String(root.Pos + root.Offset(10)) == b"TFLITE_METADATA in a description"
    with pytest.raises(ValueError, match="already contains"):
      _lite_metadata.with_normalization(patched, 2)


def test_lite_metadata_rejects_unknown_model_fields():
  builder = flatbuffers.Builder(64)
  builder.StartObject(9)
  builder.PrependUint32Slot(8, 123, 0)
  builder.Finish(builder.EndObject(), b"TFL3")
  with pytest.raises(ValueError, match="Unsupported TFLite"):
    _lite_metadata.with_normalization(bytes(builder.Output()), 2)


def _malformed_tfl3_models():
  # Out-of-bounds root offset.
  bad_root = struct.pack("<I", 64) + b"TFL3" + bytes(8)
  # Invalid vtable size (odd) and too-small vtable size (< 4).
  odd_vtable = struct.pack("<I", 12) + b"TFL3" + struct.pack("<HH", 5, 4) + struct.pack("<i", 4)
  small_vtable = struct.pack("<I", 12) + b"TFL3" + struct.pack("<HH", 2, 4) + struct.pack("<i", 4)
  # Valid vtable pointing outside the buffer.
  oob_vtable = struct.pack("<I", 8) + b"TFL3" + struct.pack("<i", 100)
  # Valid root with buffers vector claiming 999 elements beyond EOF.
  buf_builder = flatbuffers.Builder(64)
  item = buf_builder.CreateString("x")
  buf_builder.StartVector(4, 1, 4)
  buf_builder.PrependUOffsetTRelative(item)
  bad_vec = buf_builder.EndVector()
  buf_builder.StartObject(5)
  buf_builder.PrependUOffsetTRelativeSlot(4, bad_vec, 0)
  buf_builder.Finish(buf_builder.EndObject(), b"TFL3")
  oob_vec_model = bytearray(buf_builder.Output())
  r = Table(oob_vec_model, struct.unpack_from("<I", oob_vec_model)[0])
  vec_pos = r.Indirect(r.Pos + r.Offset(12))
  struct.pack_into("<I", oob_vec_model, vec_pos, 999)

  # Valid root with a metadata entry whose name string length exceeds the buffer.
  meta_builder = flatbuffers.Builder(128)
  name = meta_builder.CreateString("abc")
  meta_builder.StartObject(1)
  meta_builder.PrependUOffsetTRelativeSlot(0, name, 0)
  entry = meta_builder.EndObject()
  meta_builder.StartVector(4, 1, 4)
  meta_builder.PrependUOffsetTRelative(entry)
  meta_vec = meta_builder.EndVector()
  meta_builder.StartObject(7)
  meta_builder.PrependUOffsetTRelativeSlot(6, meta_vec, 0)
  meta_builder.Finish(meta_builder.EndObject(), b"TFL3")
  oob_str_model = bytearray(meta_builder.Output())
  mr = Table(oob_str_model, struct.unpack_from("<I", oob_str_model)[0])
  mvec = mr.Indirect(mr.Pos + mr.Offset(16))
  mentry_pos = mr.Indirect(mvec + 4)
  mentry = Table(oob_str_model, mentry_pos)
  str_pos = mentry.Indirect(mentry_pos + mentry.Offset(4))
  struct.pack_into("<I", oob_str_model, str_pos, 999)

  # Valid root whose buffers element offset points past EOF.
  elem_builder = flatbuffers.Builder(64)
  elem_item = elem_builder.CreateString("x")
  elem_builder.StartVector(4, 1, 4)
  elem_builder.PrependUOffsetTRelative(elem_item)
  elem_vec = elem_builder.EndVector()
  elem_builder.StartObject(5)
  elem_builder.PrependUOffsetTRelativeSlot(4, elem_vec, 0)
  elem_builder.Finish(elem_builder.EndObject(), b"TFL3")
  oob_elem_model = bytearray(elem_builder.Output())
  er = Table(oob_elem_model, struct.unpack_from("<I", oob_elem_model)[0])
  evec = er.Indirect(er.Pos + er.Offset(12))
  struct.pack_into("<I", oob_elem_model, evec + 4, 9999)

  return [
      b"",
      b"1234",
      b"0123TFL3",
      bad_root,
      odd_vtable,
      small_vtable,
      oob_vtable,
      bytes(oob_vec_model),
      bytes(oob_str_model),
      bytes(oob_elem_model),
  ]


@pytest.mark.parametrize("payload", _malformed_tfl3_models())
def test_lite_metadata_rejects_malformed_models(payload):
  with pytest.raises(ValueError):
    _lite_metadata.with_normalization(payload, 2)


def _assert_aligned(bundle):
  for entry in bundle.infolist():
    assert entry.compress_type == zipfile.ZIP_STORED
    assert (entry.header_offset + 30 + len(entry.filename) + len(entry.extra)) % 16 == 0


def test_lite_uses_both_legacy_networks():
  options = _bundles.hand_lite_options()
  archive = _bundles.hand_lite_bundle()
  assert archive is options.model_asset_buffer
  with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
    _assert_aligned(bundle)
    for member, source in [
        ("hand_detector.tflite", "palm_detection_lite.tflite"),
        ("hand_landmarks_detector.tflite", "hand_landmark_lite.tflite"),
    ]:
      model = bundle.read(member)
      assert model[4:8] == b"TFL3"
      assert b"TFLITE_METADATA" in model
      assert model.endswith(Path(_models.model_path(source)).read_bytes())


@pytest.mark.parametrize("complexity,files", [
    (0, ("palm_detection_lite.tflite", "hand_landmark_lite.tflite")),
    (1, ("hand_landmarker.task",)),
])
def test_hands_complexity(data_dir, tmp_path, monkeypatch, complexity, files):
  # Only the selected variant is available, even on a fully populated CI cache.
  for name in files:
    shutil.copyfile(_models.model_path(name), tmp_path / name)
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_MODELS", str(tmp_path))
  monkeypatch.setenv("MP_SOLUTIONS_COMPAT_OFFLINE", "1")
  rgb = _rgb(data_dir / "victory.jpg")
  with mp.solutions.hands.Hands(model_complexity=np.int64(complexity)) as hands:
    options = hands._base_options
    for _ in range(2):
      result = hands.process(rgb)
      assert len(result.multi_hand_landmarks[0].landmark) == 21
      assert len(result.multi_hand_world_landmarks[0].landmark) == 21
      assert result.multi_handedness[0].classification[0].label == "Left"
    hands.reset()
    assert hands._base_options is options
    assert hands.process(rgb).multi_hand_landmarks
  assert hands._base_options is None


@pytest.mark.parametrize("complexity,variant", [(0, "lite"), (1, "full"), (2, "heavy")])
def test_holistic_pose_model(data_dir, complexity, variant):
  rgb = _rgb(data_dir / "pose.jpg")
  with mp.solutions.holistic.Holistic(model_complexity=complexity, enable_segmentation=True) as h:
    options = h._base_options
    if variant == "lite":
      path = _models.model_path("holistic_landmarker.task")
      assert options.model_asset_path == path or options.model_asset_buffer == Path(path).read_bytes()
    else:
      archive = _bundles.holistic_bundle(f"pose_landmarker_{variant}.task")
      assert archive is options.model_asset_buffer
      target = "pose_landmarks_detector.tflite"
      with zipfile.ZipFile(io.BytesIO(archive)) as combined, \
           zipfile.ZipFile(_models.model_path("holistic_landmarker.task")) as original, \
           zipfile.ZipFile(_models.model_path(f"pose_landmarker_{variant}.task")) as pose:
        _assert_aligned(combined)
        assert combined.namelist() == original.namelist()
        for name in original.namelist():
          assert combined.read(name) == (pose if name == target else original).read(name)
    for _ in range(2):
      result = h.process(rgb)
      assert len(result.pose_landmarks.landmark) == 33
      assert len(result.pose_world_landmarks.landmark) == 33
      assert result.segmentation_mask.shape == rgb.shape[:2]
      assert np.isfinite(result.segmentation_mask).all()
    h.reset()
    assert h._base_options is options
  assert h._base_options is None


def _assert_same_result(actual, reference):
  def values(points):
    return [(p.x, p.y, p.z, p.visibility, p.presence) for p in points.landmark]

  for key in reference._fields:
    a, b = getattr(actual, key), getattr(reference, key)
    if b is None:
      assert a is None, key
    elif key == "segmentation_mask":
      np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)
    else:
      np.testing.assert_allclose(values(a), values(b), atol=1e-5, rtol=0, err_msg=key)


@pytest.mark.parametrize("level", [0, 1])
def test_hybrid_matches_fresh_graph(data_dir, monkeypatch, level):
  opts = dict(static_image_mode=True, model_complexity=level, enable_segmentation=True,
              refine_face_landmarks=True)
  images = [_rgb(data_dir / name) for name in ("portrait.jpg", "pose.jpg")]
  monkeypatch.setattr(config, "holistic_hybrid", False)
  with mp.solutions.holistic.Holistic(**opts) as fresh:
    refs = [fresh.process(image) for image in images]
  monkeypatch.setattr(config, "holistic_hybrid", True)
  with mp.solutions.holistic.Holistic(**opts) as hybrid:
    for i in (0, 0, 1, 1, 0):
      task = hybrid._task
      previous = hybrid._image_size
      size = images[i].shape[:2]
      _assert_same_result(hybrid.process(images[i]), refs[i])
      if previous is None or previous == size:
        assert hybrid._task is task
      else:
        assert hybrid._task is not task
      if previous == size:
        assert (hybrid._blank.height, hybrid._blank.width) == size
      else:
        assert hybrid._blank is None
    hybrid.reset()
    _assert_same_result(hybrid.process(images[1]), refs[1])
  assert hybrid._worker is None and hybrid._pose_task is None


@pytest.mark.parametrize("tracked,current,detected,retry", [
    (0.08, 0.74, False, True),
    (0.20, 0.09, True, True),
    (0.20, 0.09, False, False),
    (0.20, 0.74, True, False),
    (None, 0.74, False, True),
])
def test_heavy_wrist_retry(tracked, current, detected, retry):
  def points(visibility):
    return [SimpleNamespace(visibility=visibility)] * 33

  result = SimpleNamespace(pose_landmarks=points(tracked), left_hand_landmarks=[],
                           right_hand_landmarks=[object()] if detected else [])
  pose = SimpleNamespace(pose_landmarks=[points(current)])
  assert mp.solutions.holistic._retry_hands(result, pose) is retry


@pytest.mark.parametrize("seg", [False, True])
def test_heavy_hybrid_wrist_visibility(data_dir, monkeypatch, seg):
  opts = dict(static_image_mode=True, model_complexity=2, enable_segmentation=seg,
              refine_face_landmarks=True)
  images = [_rgb(data_dir / name) for name in ("pose.jpg", "cat.jpg", "portrait.jpg")]
  monkeypatch.setattr(config, "holistic_hybrid", False)
  with mp.solutions.holistic.Holistic(**opts) as fresh:
    refs = [fresh.process(image) for image in images]
  monkeypatch.setattr(config, "holistic_hybrid", True)
  with mp.solutions.holistic.Holistic(**opts) as hybrid:
    pose = hybrid._pose_task
    assert pose is not None
    task = hybrid._task
    for _ in range(2):
      _assert_same_result(hybrid.process(images[0]), refs[0])
      assert hybrid._task is task
    # A visible wrist can add a hand on cat, then hide one on portrait.
    for i in (1, 2, 0):
      _assert_same_result(hybrid.process(images[i]), refs[i])
      assert hybrid._pose_task is pose
    hybrid.reset()
    for i in (1, 2):
      _assert_same_result(hybrid.process(images[i]), refs[i])
  assert hybrid._worker is None and hybrid._pose_task is None


@pytest.mark.parametrize("static", [True, False])
def test_missing_holistic_mask_uses_pose(data_dir, monkeypatch, static):
  original = _base.supported_options

  def without_mask(cls, **options):
    options.pop("output_pose_segmentation_masks", None)
    options.pop("output_segmentation_mask", None)
    return original(cls, **options)

  monkeypatch.setattr(config, "holistic_hybrid", False)
  monkeypatch.setattr(_base, "supported_options", without_mask)
  rgb = _rgb(data_dir / "pose.jpg")
  with mp.solutions.holistic.Holistic(static_image_mode=static, enable_segmentation=True) as h:
    assert h._pose_task is not None
    for image in (rgb, rgb, rgb[::2, ::2]):
      mask = h.process(image).segmentation_mask
      assert mask.shape == image.shape[:2] and mask.dtype == np.float32
      assert np.isfinite(mask).all() and mask.max() > 0.5
    h.reset()
    assert h.process(np.zeros_like(rgb)).segmentation_mask is None


def test_static_holistic_does_not_track_between_images(data_dir):
  rgb = _rgb(data_dir / "pose.jpg")
  with mp.solutions.holistic.Holistic(static_image_mode=True) as h:
    h.process(_rgb(data_dir / "portrait.jpg"))
    result = h.process(rgb)
    assert result.left_hand_landmarks and result.right_hand_landmarks
    assert result.segmentation_mask is None
  with pytest.raises(ValueError, match="Closed"):
    h.process(rgb)
