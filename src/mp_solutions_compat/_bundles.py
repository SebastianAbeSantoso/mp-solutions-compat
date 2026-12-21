# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Build MediaPipe Tasks bundles in memory from verified model files."""

import io
from pathlib import Path
import shutil
import struct
import threading
import weakref
import zipfile

from mp_solutions_compat._models import file_fingerprint, model_path

_live_options = weakref.WeakValueDictionary()
_lock = threading.Lock()


def _shared_options(build, *names):
  """Share the model buffer only while at least one solution uses it."""
  import mediapipe as mp
  entries = [file_fingerprint(Path(model_path(name))) for name in names]
  paths = [path for path, _ in entries]
  key = build, tuple(entries)
  with _lock:
    options = _live_options.get(key)
    if options is None:
      options = mp.tasks.BaseOptions(model_asset_buffer=build(*paths))
      _live_options[key] = options
    return options


def model_buffer_options(model_name):
  """Share a single model file's bytes while at least one solution uses it."""
  return _shared_options(Path.read_bytes, model_name)


def hand_lite_options():
  """Load both Lite networks for HandLandmarker."""
  return _shared_options(_build_hand_lite, "palm_detection_lite.tflite", "hand_landmark_lite.tflite")


def holistic_options(pose_model):
  """Load Holistic with the requested pose landmark network."""
  return _shared_options(_build_holistic, "holistic_landmarker.task", pose_model)


def hand_lite_bundle():
  """Return the Hands Lite task archive as bytes."""
  return hand_lite_options().model_asset_buffer


def holistic_bundle(pose_model):
  """Return the selected Holistic task archive as bytes."""
  return holistic_options(pose_model).model_asset_buffer


def _bundle(entries):
  """Store uncompressed files on 16-byte boundaries for LiteRT."""
  data = io.BytesIO()
  with zipfile.ZipFile(data, "w") as archive:
    for name, model in entries:
      entry = zipfile.ZipInfo(name)
      header_size = 30 + len(name.encode("ascii"))
      padding = -(data.tell() + header_size) % 16
      if padding:
        # A ZIP extra field includes its own four-byte header.
        size = (padding - 4) % 16
        entry.extra = struct.pack("<HH", 0xFFFF, size) + bytes(size)
      with model, archive.open(entry, "w") as output:
        shutil.copyfileobj(model, output, length=1 << 20)
  return data.getvalue()


def _build_holistic(holistic_path, pose_path):
  """Replace only the pose landmark network, keeping Holistic's other models."""
  target = "pose_landmarks_detector.tflite"
  with zipfile.ZipFile(holistic_path) as holistic, zipfile.ZipFile(pose_path) as pose:
    if holistic.namelist().count(target) != 1 or pose.namelist().count(target) != 1:
      raise ValueError(f"Expected one {target} in each model bundle.")
    return _bundle((name, (pose if name == target else holistic).open(name))
                   for name in holistic.namelist())


def holistic_pose_options(pose_model=None):
  """Reuse the detector and landmark network selected for Holistic."""
  names = ["holistic_landmarker.task"]
  if pose_model is not None:
    names.append(pose_model)
  return _shared_options(_build_pose, *names)


def _build_pose(holistic_path, pose_path=None):
  detector = "pose_detector.tflite"
  landmarks = "pose_landmarks_detector.tflite"
  with zipfile.ZipFile(holistic_path) as holistic, zipfile.ZipFile(pose_path or holistic_path) as pose:
    return _bundle([(detector, holistic.open(detector)), (landmarks, pose.open(landmarks))])


def full_range_face_options():
  return _shared_options(_build_full_range_face, "face_landmarker.task",
                         "blaze_face_full_range.tflite")


def _build_full_range_face(face_path, detector_path):
  target = "face_detector.tflite"
  with zipfile.ZipFile(face_path) as face:
    if face.namelist().count(target) != 1:
      raise ValueError(f"Expected one {target} in the face model bundle.")
    return _bundle((name, detector_path.open("rb") if name == target else face.open(name))
                   for name in face.namelist())


def _build_hand_lite(palm_path, hand_path):
  """Package the legacy Lite palm and hand models for HandLandmarker."""
  from mp_solutions_compat._lite_metadata import with_normalization
  return _bundle([
      ("hand_detector.tflite", io.BytesIO(with_normalization(palm_path.read_bytes(), 2))),
      ("hand_landmarks_detector.tflite", io.BytesIO(with_normalization(hand_path.read_bytes(), 4))),
  ])
