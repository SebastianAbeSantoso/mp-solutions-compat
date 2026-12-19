# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Common code for the solution classes: input checks, running modes and warnings."""

import threading
import warnings

import numpy as np

_warned = set()
_lock = threading.Lock()


def warn_once(key, message):
  """Issue a UserWarning the first time ``key`` is seen in this process."""
  with _lock:
    if key in _warned:
      return
    _warned.add(key)
  warnings.warn(f"mp_solutions_compat: {message}", UserWarning, stacklevel=3)


def to_mp_image(image):
  """Validate an RGB HxWx3 array the way the old API did and wrap it in an ``mp.Image``."""
  import mediapipe as mp
  if not isinstance(image, np.ndarray):
    raise ValueError("Input image must be a numpy ndarray.")
  if image.ndim != 3 or image.shape[2] != 3:
    raise ValueError("Input image must contain three channel rgb data.")
  if image.dtype != np.uint8:
    image = np.clip(image, 0, 255).astype(np.uint8)
  return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))


def supported_options(options_cls, **kwargs):
  """Keep only the keyword arguments that this mediapipe version's options class accepts."""
  fields = getattr(options_cls, "__dataclass_fields__", None)
  if fields is None:
    return kwargs
  return {k: v for k, v in kwargs.items() if k in fields}


class SolutionBase:
  """Own one Tasks object and call it in IMAGE or VIDEO mode."""

  _FRAME_MS = 33  # Synthetic timestamp step, about 30 fps.

  def __init__(self, static_image_mode):
    self._static = bool(static_image_mode)
    self._timestamp_ms = 0
    self._task = None

  @property
  def _running_mode(self):
    import mediapipe as mp
    running_mode = mp.tasks.vision.RunningMode
    return running_mode.IMAGE if self._static else running_mode.VIDEO

  def _run(self, mp_image, image_method, video_method):
    if self._task is None:
      raise ValueError("Closed solution graph.")
    if self._static:
      return getattr(self._task, image_method)(mp_image)
    self._timestamp_ms += self._FRAME_MS
    return getattr(self._task, video_method)(mp_image, self._timestamp_ms)

  def reset(self):
    """Start again from a fresh Tasks object, since the Tasks API has no reset."""
    self.close()
    self._timestamp_ms = 0
    self._task = self._create()

  def _create(self):  # pragma: no cover - overridden by every solution.
    raise NotImplementedError

  def close(self):
    """Release the Tasks object. Safe to call more than once."""
    task = getattr(self, "_task", None)
    self._task = None
    if task is None:
      return
    try:
      task.close()
    except Exception:  # noqa: BLE001 - Tasks close() can fail at interpreter shutdown.
      pass

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.close()

  def __del__(self):
    self.close()


def base_options(model_name):
  """Return Tasks ``BaseOptions`` pointing at a cached copy of the model."""
  import mediapipe as mp
  from mp_solutions_compat._models import model_path
  return mp.tasks.BaseOptions(model_asset_path=model_path(model_name))


def mask_to_array(mp_image):
  """Copy a Tasks mask into a float32 HxW array, as the old API returned."""
  if mp_image is None:
    return None
  mask = np.asarray(mp_image.numpy_view(), dtype=np.float32)
  if mask.ndim == 3 and mask.shape[2] == 1:
    mask = mask[:, :, 0]
  return np.array(mask, copy=True)
