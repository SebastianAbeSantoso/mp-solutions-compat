# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""The old ``mediapipe.solutions`` package, rebuilt on the MediaPipe Tasks API."""
from mp_solutions_compat.solutions import drawing_styles  # noqa: F401
from mp_solutions_compat.solutions import drawing_utils  # noqa: F401
from mp_solutions_compat.solutions import face_detection  # noqa: F401
from mp_solutions_compat.solutions import face_mesh  # noqa: F401
from mp_solutions_compat.solutions import face_mesh_connections  # noqa: F401
from mp_solutions_compat.solutions import hands  # noqa: F401
from mp_solutions_compat.solutions import hands_connections  # noqa: F401
from mp_solutions_compat.solutions import holistic  # noqa: F401
from mp_solutions_compat.solutions import pose  # noqa: F401
from mp_solutions_compat.solutions import pose_connections  # noqa: F401
from mp_solutions_compat.solutions import selfie_segmentation  # noqa: F401


def __getattr__(name):
  if name == "objectron":
    raise AttributeError(
        "mp_solutions_compat does not support Objectron: the Tasks API has no replacement for it.")
  raise AttributeError(f"module 'mediapipe.solutions' has no attribute {name!r}")
