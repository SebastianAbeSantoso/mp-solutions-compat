# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Common code for the solution classes: input checks, running modes and warnings."""

import numbers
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


class EmptyImageError(ValueError, RuntimeError):
  """An image with no pixels. The old API raised RuntimeError here, so this is both."""


def to_mp_image(image):
  """Validate an RGB HxWx3 array the way the old API did and wrap it in an ``mp.Image``."""
  import mediapipe as mp
  from mp_solutions_compat import config
  if not isinstance(image, np.ndarray):
    raise ValueError("Input image must be a numpy ndarray.")
  if image.ndim != 3 or image.shape[2] != 3:
    raise ValueError("Input image must contain three channel rgb data.")
  if image.shape[0] == 0 or image.shape[1] == 0:
    raise EmptyImageError("Input image is empty.")
  if image.dtype != np.uint8:
    floating = np.issubdtype(image.dtype, np.floating)
    if not floating and not np.issubdtype(image.dtype, np.integer):
      raise TypeError("RGB values must be integers or floating-point numbers.")
    low, high = image.min(), image.max()
    if not (0 <= low and high <= 255):
      raise ValueError("RGB values must be finite and in the range 0 to 255.")
    if floating and 0 < high <= 1:
      if config.scale_float_images:
        image = image * 255.0
      else:
        warn_once("float01", "float image with values from 0 to 1 will look almost black; "
                  "pass uint8 or set MP_SOLUTIONS_COMPAT_SCALE_FLOAT_IMAGES=1 to scale it.")
    image = image.astype(np.uint8)
  data = np.ascontiguousarray(image)
  mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=data)
  # Older MediaPipe builds (e.g. 0.10.33) wrap the buffer without copying or
  # retaining a reference to temporary arrays created above.
  if hasattr(mp_image, "__dict__") and np.shares_memory(mp_image.numpy_view(), data):
    mp_image._mp_solutions_compat_data = data
  return mp_image


def validate_choice(name, value, allowed):
  """Accept integer option indices, including NumPy integers."""
  if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
    raise TypeError(f"{name} must be an integer.")
  if value not in allowed:
    raise ValueError(f"{name} must be one of {tuple(allowed)}.")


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
    self._base_options = None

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
    self._close_task()
    self._timestamp_ms = 0
    self._task = self._create()

  def _create(self):  # pragma: no cover - overridden by every solution.
    raise NotImplementedError

  def close(self):
    """Release the Tasks object. Safe to call more than once."""
    self._close_task()
    self._base_options = None

  def _close_task(self):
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
  """Return Tasks ``BaseOptions`` for a cached copy of the model.

  MediaPipe cannot open a model path with non-ASCII characters on Windows, for
  example under a user folder with an accented name, so such models are passed
  as bytes.
  """
  import mediapipe as mp
  from mp_solutions_compat._models import model_path
  path = model_path(model_name)
  if not path.isascii():
    from mp_solutions_compat._bundles import model_buffer_options
    return model_buffer_options(model_name)
  return mp.tasks.BaseOptions(model_asset_path=path)


def mask_to_array(mp_image):
  """Copy a Tasks mask into a float32 HxW array, as the old API returned."""
  if mp_image is None:
    return None
  mask = np.asarray(mp_image.numpy_view(), dtype=np.float32)
  if mask.ndim == 3 and mask.shape[2] == 1:
    mask = mask[:, :, 0]
  return np.array(mask, copy=True)
