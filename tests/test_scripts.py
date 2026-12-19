# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Runs old tutorial-style scripts, unchanged, in a subprocess.

The scripts in tests/scripts are written the way MediaPipe Solutions code was
written before 0.10.30 (webcam loops read a short video instead). Each must
exit cleanly with the shim installed.
"""
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
SCRIPTS = sorted((pathlib.Path(__file__).parent / "scripts").glob("t*.py"))


@pytest.fixture(scope="module")
def workdir(tmp_path_factory, data_dir):
  root = tmp_path_factory.mktemp("scripts")
  try:
    (root / "data").symlink_to(data_dir, target_is_directory=True)
  except OSError:  # Windows without Developer Mode cannot make symlinks.
    shutil.copytree(data_dir, root / "data")
  work = root / "run"
  work.mkdir()
  for name, src in [("hand", "victory.jpg"), ("body", "pose.jpg"), ("face", "portrait.jpg")]:
    img = cv2.imread(str(data_dir / src))
    h, w = img.shape[:2]
    vw = cv2.VideoWriter(str(work / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    for i in range(20):
      dx = int(0.1 * w * np.sin(i / 20 * 2 * np.pi))
      vw.write(cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, 0]]), (w, h),
                              borderMode=cv2.BORDER_REPLICATE))
    vw.release()
  for s in SCRIPTS:
    shutil.copy(s, work / s.name)
  return work


@pytest.mark.parametrize("script", [s.name for s in SCRIPTS])
def test_script_runs_unchanged(workdir, script):
  if script == "t02_finger_counter.py":
    pytest.importorskip("google.protobuf")
  r = subprocess.run([sys.executable, script], cwd=workdir, capture_output=True, text=True,
                     timeout=300, env=dict(os.environ))
  assert r.returncode == 0, r.stderr[-2000:]
