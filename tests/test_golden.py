# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Compares the shim with results saved from mediapipe 0.10.21 (tests/golden).

Known differences between the old graphs and the Tasks models are listed in
KNOWN and skipped. Everything else must match in detection counts and
handedness labels, and landmarks must be within the tolerances in TOL.
"""
import json
import math
import pathlib

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
import mediapipe as mp  # noqa: E402

GOLDEN = json.loads((pathlib.Path(__file__).parent / "golden" / "old_static.json").read_text())

# Pairs of (image, result) where the Tasks models disagree with the old graphs.
KNOWN = {
    ("portrait.jpg", "hands"),               # old found a hand in folded arms; Tasks finds none
    ("cat.jpg", "holistic"),                 # Tasks holistic sees a pose in the cat photo
    ("pose.jpg", "holistic.face"),           # Tasks holistic misses the small face in a full-body shot
    ("portrait.jpg", "holistic.right_hand"),  # Tasks holistic finds a hand the old graph didn't
}
TOL = {"hands": 0.03, "pose": 0.02, "face_mesh": 0.02}


def _rgb(path):
  return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def _mean_dist(a, b):
  return sum(math.dist((p.x, p.y), q[:2]) for p, q in zip(a.landmark, b)) / len(b)


@pytest.fixture(scope="module")
def solutions():
  s = mp.solutions
  objs = dict(
      hands=s.hands.Hands(static_image_mode=True, max_num_hands=2),
      pose=s.pose.Pose(static_image_mode=True, enable_segmentation=True),
      face_mesh=s.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True),
      face_det=s.face_detection.FaceDetection(model_selection=1),
      selfie=s.selfie_segmentation.SelfieSegmentation(model_selection=0),
  )
  yield objs
  for o in objs.values():
    o.close()


@pytest.mark.parametrize("image", sorted(GOLDEN))
def test_hands(solutions, data_dir, image):
  if (image, "hands") in KNOWN:
    pytest.skip("known difference")
  old = GOLDEN[image]["hands"]
  r = solutions["hands"].process(_rgb(data_dir / image))
  assert len(r.multi_hand_landmarks or []) == len(old["lm"] or [])
  used = set()
  for i, hand in enumerate(old["lm"] or []):
    d, j = min((_mean_dist(h, hand), j) for j, h in enumerate(r.multi_hand_landmarks) if j not in used)
    used.add(j)
    assert d < TOL["hands"]
    assert (r.multi_handedness[j].classification[0].label
            == old["handed"][i]["classification"][0]["label"])


@pytest.mark.parametrize("image", sorted(GOLDEN))
def test_pose(solutions, data_dir, image):
  old = GOLDEN[image]["pose"]
  rgb = _rgb(data_dir / image)
  r = solutions["pose"].process(rgb)
  assert (r.pose_landmarks is None) == (old["lm"] is None)
  if old["lm"]:
    assert _mean_dist(r.pose_landmarks, old["lm"][0]) < TOL["pose"]
    assert r.segmentation_mask.shape == rgb.shape[:2]
    assert abs(float(r.segmentation_mask.mean()) - old["mask_mean"]) < 0.02
    assert not r.pose_landmarks.landmark[0].HasField("presence")


@pytest.mark.parametrize("image", sorted(GOLDEN))
def test_face_mesh(solutions, data_dir, image):
  old = GOLDEN[image]["face_mesh"]["lm"]
  r = solutions["face_mesh"].process(_rgb(data_dir / image))
  assert len(r.multi_face_landmarks or []) == len(old or [])
  if old:
    assert len(r.multi_face_landmarks[0].landmark) == len(old[0]) == 478
    assert _mean_dist(r.multi_face_landmarks[0], old[0]) < TOL["face_mesh"]


@pytest.mark.parametrize("image", sorted(GOLDEN))
def test_face_detection(solutions, data_dir, image):
  old = GOLDEN[image]["face_det"] or []
  r = solutions["face_det"].process(_rgb(data_dir / image))
  assert len(r.detections or []) == len(old)
  for new, o in zip(r.detections or [], old):
    a = new.location_data.relative_bounding_box
    b = o["locationData"]["relativeBoundingBox"]
    assert abs(a.xmin - b["xmin"]) < 0.03 and abs(a.width - b["width"]) < 0.03
    assert len(new.location_data.relative_keypoints) == 6


@pytest.mark.parametrize("image", sorted(GOLDEN))
def test_selfie(solutions, data_dir, image):
  old = GOLDEN[image]["selfie"]
  mask = solutions["selfie"].process(_rgb(data_dir / image)).segmentation_mask
  assert list(mask.shape) == old["shape"] and mask.dtype == np.float32
  assert abs(float(mask.mean()) - old["mask_mean"]) < 0.02


@pytest.mark.parametrize("image", sorted(GOLDEN))
def test_holistic(data_dir, image):
  if (image, "holistic") in KNOWN:
    pytest.skip("known difference")
  old = GOLDEN[image]["holistic"]
  with mp.solutions.holistic.Holistic(static_image_mode=True, refine_face_landmarks=True) as h:
    r = h.process(_rgb(data_dir / image))
  for key in ["pose", "left_hand", "right_hand", "face"]:
    if (image, "holistic." + key) in KNOWN:
      continue
    got, want = getattr(r, key + "_landmarks"), old[key + "_landmarks"]
    assert (got is None) == (not want), key
    if want:
      assert _mean_dist(got, want[0]) < 0.06, key


def test_refine_false_gives_468(data_dir):
  with mp.solutions.face_mesh.FaceMesh(static_image_mode=True) as fm:
    r = fm.process(_rgb(data_dir / "portrait.jpg"))
  assert len(r.multi_face_landmarks[0].landmark) == 468


def test_video_mode_runs(data_dir):
  img = _rgb(data_dir / "victory.jpg")
  with mp.solutions.hands.Hands() as hands:
    for dx in range(0, 40, 4):
      r = hands.process(np.roll(img, dx, axis=1))
      assert r.multi_hand_landmarks
