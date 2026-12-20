# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Unofficial compatibility layer that brings back ``mediapipe.solutions`` on MediaPipe 0.10.33+.

Google removed the Solutions API (mp.solutions.hands, pose, face_mesh, ...) from
the mediapipe Python package in 0.10.30. This package rebuilds it on the Tasks
API, so old scripts keep working on new Python versions. It is not made by or
affiliated with Google.

Installing the package is usually enough: a startup hook adds
``mediapipe.solutions`` the moment ``mediapipe`` is imported. If the hook is off
(MP_SOLUTIONS_COMPAT_AUTO=0), add ``import mp_solutions_compat`` before
``import mediapipe``, or call ``mp_solutions_compat.install()``.
"""
import importlib.util
import sys
import types

from mp_solutions_compat._types import message_to_dict  # noqa: F401 - public API.

__version__ = "0.2.2"

_SUBMODULES = (
    "drawing_styles", "drawing_utils", "face_detection", "face_mesh", "face_mesh_connections",
    "hands", "hands_connections", "holistic", "pose", "pose_connections", "selfie_segmentation")

def _has_real_solutions(mp) -> bool:
  sol = mp.__dict__.get("solutions")
  return sol is not None and not getattr(sol, "__name__", "").startswith("mp_solutions_compat")


def install(force: bool = False) -> bool:
  """Add ``mediapipe.solutions`` and ``mediapipe.python.solutions``.

  Does nothing on mediapipe versions that still have the real Solutions API,
  unless force=True. Returns True if the shim is now in place.
  """
  import mediapipe as mp
  if _has_real_solutions(mp) and not force:
    return False
  from mp_solutions_compat import solutions

  mp.solutions = solutions
  sys.modules["mediapipe.solutions"] = solutions
  python_pkg = sys.modules.get("mediapipe.python")
  if python_pkg is None:
    python_pkg = types.ModuleType("mediapipe.python")
    python_pkg.__path__ = []
    sys.modules["mediapipe.python"] = python_pkg
    mp.python = python_pkg
  python_pkg.solutions = solutions
  sys.modules["mediapipe.python.solutions"] = solutions
  for name in _SUBMODULES:
    mod = getattr(solutions, name)
    sys.modules[f"mediapipe.solutions.{name}"] = mod
    sys.modules[f"mediapipe.python.solutions.{name}"] = mod

  _install_format_aliases(mp)
  _patch_json_format()
  return True


def _format_module(parent, name, fallback=None):
  """Prefer native modules and propagate failures inside existing modules."""
  fullname = f"{parent.__name__}.{name}"
  module = sys.modules.get(fullname)
  if module is None:
    try:
      module = importlib.import_module(fullname)
    except ModuleNotFoundError as exc:
      if exc.name != fullname:
        raise
      module = fallback
      if module is None:
        module = types.ModuleType(fullname)
        module.__path__ = []
      sys.modules[fullname] = module
  setattr(parent, name, module)
  return module


def _install_format_aliases(mp):
  from mp_solutions_compat import _types

  framework = _format_module(mp, "framework")
  formats = _format_module(framework, "formats")
  for name in ("landmark_pb2", "classification_pb2", "detection_pb2", "location_data_pb2"):
    _format_module(formats, name, _types)


def _patch_json_format():
  """Teach ``MessageToDict`` and ``MessageToJson`` about this package's result objects."""
  try:
    from google.protobuf import json_format
  except ImportError:
    return
  from _mp_solutions_compat_hook import patch_json_format
  patch_json_format(json_format)


# Install on import when mediapipe is present. A missing mediapipe is not an
# error here, but any other import problem should surface.
if importlib.util.find_spec("mediapipe") is not None:
  install()
