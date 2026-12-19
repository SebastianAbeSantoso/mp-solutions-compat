# Copyright 2026 The mp-solutions-compat authors. Apache-2.0.
"""Shared plumbing: input checks, running modes, timestamps and warnings."""
from __future__ import annotations

import collections
import threading
import warnings

import numpy as np

_warned = set()
_lock = threading.Lock()


def warn_once(key: str, message: str) -> None:
  with _lock:
    if key in _warned:
      return
    _warned.add(key)
  warnings.warn(f"mp_solutions_compat: {message}", UserWarning, stacklevel=3)


def to_mp_image(image):
  """Checks an RGB uint8 HxWx3 array the way the old API did and wraps it."""
  import mediapipe as mp
  if not isinstance(image, np.ndarray):
    raise ValueError("Input image must be a numpy ndarray.")
  if image.ndim != 3 or image.shape[2] != 3:
    raise ValueError("Input image must contain three channel rgb data.")
  if image.dtype != np.uint8:
    image = np.clip(image, 0, 255).astype(np.uint8)
  return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))


def make_result(name: str, fields):
  return collections.namedtuple(name, fields)


class SolutionBase:
  """Owns one Tasks object and feeds it IMAGE or VIDEO mode calls."""

  _FRAME_MS = 33  # synthetic timestamp step, about 30 fps

  def __init__(self, static_image_mode: bool):
    self._static = bool(static_image_mode)
    self._ts = 0
    self._task = None

  @property
  def _running_mode(self):
    import mediapipe as mp
    rm = mp.tasks.vision.RunningMode
    return rm.IMAGE if self._static else rm.VIDEO

  def _run(self, mp_image, image_fn: str, video_fn: str):
    if self._task is None:
      raise ValueError("Closed solution graph.")
    if self._static:
      return getattr(self._task, image_fn)(mp_image)
    self._ts += self._FRAME_MS
    return getattr(self._task, video_fn)(mp_image, self._ts)

  def reset(self):
    """The old API rebuilt its graph here. Tasks have no reset, so a new one is made."""
    self.close()
    self._ts = 0
    self._task = self._create()

  def _create(self):  # pragma: no cover - overridden
    raise NotImplementedError

  def close(self):
    if self._task is not None:
      try:
        self._task.close()
      except Exception:  # noqa: BLE001 - close errors at shutdown are harmless
        pass
      self._task = None

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  def __del__(self):
    try:
      self.close()
    except Exception:  # noqa: BLE001
      pass


def base_options(model_name: str):
  import mediapipe as mp
  from mp_solutions_compat._models import model_path
  return mp.tasks.BaseOptions(model_asset_path=model_path(model_name))


def mask_to_array(mp_image):
  if mp_image is None:
    return None
  arr = np.asarray(mp_image.numpy_view(), dtype=np.float32)
  if arr.ndim == 3 and arr.shape[2] == 1:
    arr = arr[:, :, 0]
  return np.array(arr, copy=True)
