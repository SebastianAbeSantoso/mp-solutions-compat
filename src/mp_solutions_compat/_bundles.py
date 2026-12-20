# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Build MediaPipe Tasks bundles in memory from verified model files."""

import io
from pathlib import Path
import struct
import zipfile

from mp_solutions_compat._models import model_path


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
      archive.writestr(entry, model)
  return data.getvalue()


def holistic_bundle(pose_model):
  """Replace only the pose landmark network, keeping Holistic's other models."""
  target = "pose_landmarks_detector.tflite"
  with zipfile.ZipFile(model_path("holistic_landmarker.task")) as holistic, \
       zipfile.ZipFile(model_path(pose_model)) as pose:
    if holistic.namelist().count(target) != 1 or pose.namelist().count(target) != 1:
      raise ValueError(f"Expected one {target} in each model bundle.")
    return _bundle((name, (pose if name == target else holistic).read(name))
                   for name in holistic.namelist())


def hand_lite_bundle():
  """Package the legacy Lite palm and hand models for HandLandmarker."""
  from mp_solutions_compat._lite_metadata import with_normalization
  palm = Path(model_path("palm_detection_lite.tflite")).read_bytes()
  hand = Path(model_path("hand_landmark_lite.tflite")).read_bytes()
  return _bundle([
      ("hand_detector.tflite", with_normalization(palm, 2)),
      ("hand_landmarks_detector.tflite", with_normalization(hand, 4)),
  ])
