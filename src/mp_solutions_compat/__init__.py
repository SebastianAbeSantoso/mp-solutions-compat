# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Unofficial compatibility layer that brings back ``mediapipe.solutions`` on MediaPipe 1.x.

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

__version__ = "0.1.0.dev0"

_SUBMODULES = (
    "drawing_styles", "drawing_utils", "face_detection", "face_mesh", "face_mesh_connections",
    "hands", "hands_connections", "holistic", "pose", "pose_connections", "selfie_segmentation")

_installed = False


def _has_real_solutions(mp) -> bool:
  sol = mp.__dict__.get("solutions")
  return sol is not None and not getattr(sol, "__name__", "").startswith("mp_solutions_compat")


def install(force: bool = False) -> bool:
  """Add ``mediapipe.solutions`` and ``mediapipe.python.solutions``.

  Does nothing on mediapipe versions that still have the real Solutions API,
  unless force=True. Returns True if the shim is now in place.
  """
  global _installed
  import mediapipe as mp
  if _has_real_solutions(mp) and not force:
    return False
  from mp_solutions_compat import _types, solutions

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

  # Old code often builds landmark lists to draw with
  # ``from mediapipe.framework.formats import landmark_pb2``; point it at the plain types.
  if "mediapipe.framework" not in sys.modules:
    fw = types.ModuleType("mediapipe.framework")
    fw.__path__ = []
    formats = types.ModuleType("mediapipe.framework.formats")
    formats.__path__ = []
    for n in ("landmark_pb2", "classification_pb2", "detection_pb2", "location_data_pb2"):
      setattr(formats, n, _types)
      sys.modules[f"mediapipe.framework.formats.{n}"] = _types
    fw.formats = formats
    sys.modules["mediapipe.framework"] = fw
    sys.modules["mediapipe.framework.formats"] = formats
    mp.framework = fw
  _patch_json_format()
  _installed = True
  return True


def _patch_json_format():
  """Make ``MessageToDict`` and ``MessageToJson`` accept this package's result objects.

  Only objects from this package are handled here; real protobuf messages go
  to the original functions unchanged.
  """
  try:
    from google.protobuf import json_format
  except ImportError:
    return
  if getattr(json_format, "_mp_solutions_compat", False):
    return
  from mp_solutions_compat._types import _Message
  orig_dict, orig_json = json_format.MessageToDict, json_format.MessageToJson

  def MessageToDict(message, *args, **kwargs):  # noqa: N802
    if isinstance(message, _Message):
      return message.to_dict()
    return orig_dict(message, *args, **kwargs)

  def MessageToJson(message, *args, **kwargs):  # noqa: N802
    if isinstance(message, _Message):
      import json
      return json.dumps(message.to_dict(), indent=kwargs.get("indent", 2))
    return orig_json(message, *args, **kwargs)

  json_format.MessageToDict = MessageToDict
  json_format.MessageToJson = MessageToJson
  json_format._mp_solutions_compat = True


# Install on import when mediapipe is present. A missing mediapipe is not an
# error here, but any other import problem should surface.
if importlib.util.find_spec("mediapipe") is not None:
  install()
