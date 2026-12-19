# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
import os
import pathlib
import urllib.request

import pytest

HERE = pathlib.Path(__file__).parent
IMAGES = ["burger.jpg", "cat.jpg", "fist.jpg", "left_hands.jpg", "pointing_up.jpg", "portrait.jpg",
          "pose.jpg", "right_hands.jpg", "thumb_up.jpg", "victory.jpg"]
# Test photos from MediaPipe's own public test assets.
ASSETS = "https://storage.googleapis.com/mediapipe-assets/"


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
  d = pathlib.Path(os.environ.get("MP_SOLUTIONS_COMPAT_TESTDATA", tmp_path_factory.mktemp("data")))
  d.mkdir(parents=True, exist_ok=True)
  for name in IMAGES:
    p = d / name
    if not p.exists():
      try:
        urllib.request.urlretrieve(ASSETS + name, p)
      except OSError as e:
        pytest.skip(f"test images not reachable: {e}")
  return d
