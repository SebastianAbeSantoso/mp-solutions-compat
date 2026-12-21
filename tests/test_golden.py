# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Compares the shim with results saved from mediapipe 0.10.21 (tests/golden).

Known differences from the legacy default models are reported as expected
failures. Other cases must match detection counts and handedness labels,
and landmark distances must fall within the specified tolerances.
"""
import json
import math
import pathlib

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
import mediapipe as mp  # noqa: E402

GOLDEN = json.loads((pathlib.Path(__file__).parent / "golden" / "old_static.json").read_text())

# Results that can differ from the legacy Full reference, by pose model.
HOLISTIC_DIFFERENCES = {
    ("pose.jpg", "face"): {0, 1, 2},
    ("cat.jpg", "pose"): {0, 2},
    ("cat.jpg", "left_hand"): {0},
    ("portrait.jpg", "right_hand"): {0, 2},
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
      hands_lite=s.hands.Hands(static_image_mode=True, model_complexity=0),
      pose=s.pose.Pose(static_image_mode=True, enable_segmentation=True),
      face_mesh=s.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True),
      face_det=s.face_detection.FaceDetection(model_selection=1),
      selfie=s.selfie_segmentation.SelfieSegmentation(model_selection=0),
  )
  yield objs
  for o in objs.values():
    o.close()


@pytest.mark.parametrize("image", sorted(GOLDEN))
@pytest.mark.parametrize("variant", ["hands", "hands_lite"])
def test_hands(solutions, data_dir, image, variant):
  old = GOLDEN[image]["hands"]
  r = solutions[variant].process(_rgb(data_dir / image))
  if image == "portrait.jpg" and variant == "hands" and not r.multi_hand_landmarks:
    pytest.xfail("Hands Full misses the hand in folded arms")
  assert len(r.multi_hand_landmarks or []) == len(old["lm"] or [])
  used = set()
  for i, hand in enumerate(old["lm"] or []):
    d, j = min((_mean_dist(h, hand), j) for j, h in enumerate(r.multi_hand_landmarks) if j not in used)
    used.add(j)
    label = r.multi_handedness[j].classification[0].label
    expected = old["handed"][i]["classification"][0]["label"]
    if variant == "hands_lite" and image == "portrait.jpg" and label != expected:
      assert d < 0.05
      pytest.xfail("Hands Lite reverses the label on the folded-arm portrait")
    assert d < TOL["hands"]
    assert label == expected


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
@pytest.mark.parametrize("complexity", [0, 1, 2])
def test_holistic(data_dir, image, complexity):
  old = GOLDEN[image]["holistic"]
  with mp.solutions.holistic.Holistic(static_image_mode=True, refine_face_landmarks=True,
                                      model_complexity=complexity) as h:
    r = h.process(_rgb(data_dir / image))
  differences = []
  for key in ["pose", "left_hand", "right_hand", "face"]:
    got, want = getattr(r, key + "_landmarks"), old[key + "_landmarks"]
    if (got is None) != (not want):
      assert complexity in HOLISTIC_DIFFERENCES.get((image, key), ()), key
      differences.append(key)
      continue
    if want:
      assert _mean_dist(got, want[0]) < 0.06, key
  if differences:
    pytest.xfail(f"Holistic {complexity} differs on {image} for {', '.join(differences)}")


@pytest.mark.parametrize("complexity,hybrid,refine", [(0, False, False), (1, True, True),
                                                     (2, False, True)])
def test_recover_profile(data_dir, monkeypatch, complexity, hybrid, refine):
  from mp_solutions_compat import config
  monkeypatch.setattr(config, "holistic_face_recovery", True)
  monkeypatch.setattr(config, "holistic_hybrid", hybrid)
  rgb = _rgb(data_dir / "pose.jpg")
  reference = GOLDEN["pose.jpg"]["holistic"]["face_landmarks"][0]
  with mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=complexity,
                                      refine_face_landmarks=refine, enable_segmentation=True) as h:
    result = h.process(rgb)
    assert result.pose_landmarks and result.left_hand_landmarks and result.right_hand_landmarks
    assert result.segmentation_mask.shape == rgb.shape[:2]
    assert len(result.face_landmarks.landmark) == (478 if refine else 468)
    assert _mean_dist(result.face_landmarks, reference) < 0.01
    h.reset()
    assert h.process(_rgb(data_dir / "cat.jpg")).face_landmarks is None
  assert not h._recovery._tasks


def test_static_holistic_models_produce_distinct_poses(data_dir):
  rgb = _rgb(data_dir / "pose.jpg")
  poses = []
  for complexity in range(3):
    with mp.solutions.holistic.Holistic(static_image_mode=True, model_complexity=complexity) as h:
      landmarks = h.process(rgb).pose_landmarks.landmark
      points = np.array([(p.x, p.y) for p in landmarks])
      assert all(not np.allclose(points, prior, atol=1e-4) for prior in poses)
      poses.append(points)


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
