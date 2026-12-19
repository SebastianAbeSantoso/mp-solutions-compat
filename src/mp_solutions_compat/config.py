# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Settings that change how results are reported.

legacy_handedness: the old Solutions API labeled hands as if the image were a
mirrored selfie, so a right hand in an ordinary photo was labeled "Left". The
Tasks API labels the person's real hand. True (the default) keeps the old
labels so existing scripts behave the same. Set the environment variable
MP_SOLUTIONS_COMPAT_HANDEDNESS=tasks, or this attribute to False, to get the
Tasks labels instead.
"""
import os

legacy_handedness = os.environ.get("MP_SOLUTIONS_COMPAT_HANDEDNESS", "legacy").lower() != "tasks"
