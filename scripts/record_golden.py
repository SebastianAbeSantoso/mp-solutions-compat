# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Record Solutions results on a folder of images and save them as JSON.

Run it with mediapipe 0.10.21 (Python 3.12 or older) to make the golden file in
tests/golden. Run it with this package installed to see what the shim returns
for the same images, then compare the two files.

Usage: python record_golden.py IMAGE_DIR OUT_DIR [OUT_NAME]
"""
import glob
import json
import os
import sys

import cv2
import mediapipe as mp

try:
  from google.protobuf.json_format import MessageToDict
except ImportError:  # mediapipe 1.x has no protobuf dependency.
  from mp_solutions_compat import message_to_dict as MessageToDict


def landmark_lists(found):
  """Return [[x, y, z, visibility, presence], ...] per detected item, or None."""
  if found is None:
    return None
  items = found if isinstance(found, list) else [found]
  return [[[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in item.landmark]
          for item in items]


def record(image_dir):
  results = {}
  solutions = mp.solutions
  with solutions.hands.Hands(static_image_mode=True, max_num_hands=2) as hands, \
       solutions.pose.Pose(static_image_mode=True, enable_segmentation=True) as pose, \
       solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True) as face_mesh, \
       solutions.face_detection.FaceDetection(model_selection=1) as face_detection, \
       solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as selfie, \
       solutions.holistic.Holistic(static_image_mode=True, enable_segmentation=True,
                                   refine_face_landmarks=True) as holistic:
    for path in sorted(glob.glob(os.path.join(image_dir, "*.jpg"))):
      bgr = cv2.imread(path)
      if bgr is None:
        print(f"skipping unreadable image {path}", file=sys.stderr)
        continue
      rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
      hand_result = hands.process(rgb)
      pose_result = pose.process(rgb)
      face_mesh_result = face_mesh.process(rgb)
      face_detection_result = face_detection.process(rgb)
      selfie_mask = selfie.process(rgb).segmentation_mask
      holistic_result = holistic.process(rgb)
      handedness = hand_result.multi_handedness
      detections = face_detection_result.detections
      pose_mask = pose_result.segmentation_mask
      results[os.path.basename(path)] = {
          "hands": {
              "lm": landmark_lists(hand_result.multi_hand_landmarks),
              "world": landmark_lists(hand_result.multi_hand_world_landmarks),
              "handed": [MessageToDict(h) for h in handedness] if handedness else None,
          },
          "pose": {
              "lm": landmark_lists(pose_result.pose_landmarks),
              "world": landmark_lists(pose_result.pose_world_landmarks),
              "mask_mean": None if pose_mask is None else float(pose_mask.mean()),
          },
          "face_mesh": {"lm": landmark_lists(face_mesh_result.multi_face_landmarks)},
          "face_det": [MessageToDict(d) for d in detections] if detections else None,
          "selfie": {
              "mask_mean": float(selfie_mask.mean()),
              "shape": list(selfie_mask.shape),
              "dtype": str(selfie_mask.dtype),
          },
          "holistic": {
              key: landmark_lists(getattr(holistic_result, key))
              for key in ["pose_landmarks", "left_hand_landmarks", "right_hand_landmarks",
                          "face_landmarks"]
          },
      }
      print(os.path.basename(path), "hands:", len(hand_result.multi_hand_landmarks or []))
  return results


def main():
  image_dir, out_dir = sys.argv[1], sys.argv[2]
  out_name = sys.argv[3] if len(sys.argv) > 3 else "old_static.json"
  with open(os.path.join(out_dir, out_name), "w") as f:
    json.dump(record(image_dir), f)


if __name__ == "__main__":
  main()
