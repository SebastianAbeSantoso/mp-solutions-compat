# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Settings that change how results are reported.

Every setting defaults to the behavior of mediapipe 0.10.21, so existing scripts
behave the same. Each one can be changed with an environment variable (read
when this module is first imported) or by setting the attribute in code before
creating a solution, for example ``mp_solutions_compat.config.drawing_fixes = True``.

legacy_handedness (default True)
  The old Solutions API labeled hands as if the image were a mirrored selfie,
  so a right hand in an ordinary photo was labeled "Left". True keeps the old
  labels. Set MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks, or this attribute to False,
  to get the person's real hand as the Tasks API reports it.

drawing_fixes (default False)
  The old drawing_utils dropped landmarks outside the image, and draw_detection
  drew stray marks at the top-left corner for key points or boxes outside the
  image. True draws points, lines, and boxes that are partly outside the image,
  clipped at its edges. Environment: MP_SOLUTIONS_COMPAT_DRAWING_FIXES=1.

holistic_face_recovery (default False)
  Retry missing faces in static photos using pose-guided crops.
  Environment: MP_SOLUTIONS_COMPAT_HOLISTIC_FACE_RECOVERY=1.

holistic_hybrid (default False)
  Run Pose and Holistic in parallel for static images at all complexity levels.
  Environment: MP_SOLUTIONS_COMPAT_HOLISTIC_HYBRID=1.

scale_float_images (default False)
  The old API refused float images with a TypeError. This package accepts float
  images holding 0 to 255 values. An image of floats from 0 to 1 would come out
  almost black, so by default it warns once. True multiplies such images by 255
  first. Environment: MP_SOLUTIONS_COMPAT_SCALE_FLOAT_IMAGES=1.
"""
import os

_FALSE = ("", "0", "false", "no", "off")


def env_flag(name, default=False):
  """Read an on/off environment variable. "0", "false", "no", and "off" mean off."""
  value = os.environ.get(name)
  if value is None:
    return default
  return value.strip().lower() not in _FALSE


legacy_handedness = (
    os.environ.get("MP_SOLUTIONS_COMPAT_HANDEDNESS", "legacy").strip().lower() != "tasks")
holistic_hybrid = env_flag("MP_SOLUTIONS_COMPAT_HOLISTIC_HYBRID")
holistic_face_recovery = env_flag("MP_SOLUTIONS_COMPAT_HOLISTIC_FACE_RECOVERY")
drawing_fixes = env_flag("MP_SOLUTIONS_COMPAT_DRAWING_FIXES")
scale_float_images = env_flag("MP_SOLUTIONS_COMPAT_SCALE_FLOAT_IMAGES")
