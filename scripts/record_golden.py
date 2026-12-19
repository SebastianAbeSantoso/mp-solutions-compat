"""Run the old MediaPipe Solutions (0.10.21) on test images and save results as JSON."""
import json, sys, glob, os
import cv2, numpy as np
import mediapipe as mp
try:
    from google.protobuf.json_format import MessageToDict
except ImportError:
    from mp_solutions_compat import message_to_dict as MessageToDict
import os as _o

data, out = sys.argv[1], sys.argv[2]
imgs = sorted(glob.glob(os.path.join(data, "*.jpg")))

def lms(lst):
    if lst is None: return None
    return [[[l.x, l.y, l.z, l.visibility, l.presence] for l in h.landmark] for h in (lst if isinstance(lst, list) else [lst])]

res = {}
with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1) as hands, \
     mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=True) as pose, \
     mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True) as fm, \
     mp.solutions.face_detection.FaceDetection(model_selection=1) as fd, \
     mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0) as ss, \
     mp.solutions.holistic.Holistic(static_image_mode=True, enable_segmentation=True, refine_face_landmarks=True) as hol:
    for p in imgs:
        name = os.path.basename(p)
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        r = {}
        h = hands.process(rgb)
        r["hands"] = {"lm": lms(h.multi_hand_landmarks), "world": lms(h.multi_hand_world_landmarks),
                      "handed": [MessageToDict(c) for c in h.multi_handedness] if h.multi_handedness else None}
        po = pose.process(rgb)
        r["pose"] = {"lm": lms(po.pose_landmarks), "world": lms(po.pose_world_landmarks),
                     "mask_mean": None if po.segmentation_mask is None else float(po.segmentation_mask.mean())}
        f = fm.process(rgb)
        r["face_mesh"] = {"lm": lms(f.multi_face_landmarks)}
        d = fd.process(rgb)
        r["face_det"] = [MessageToDict(x) for x in d.detections] if d.detections else None
        s = ss.process(rgb)
        r["selfie"] = {"mask_mean": float(s.segmentation_mask.mean()), "shape": list(s.segmentation_mask.shape),
                       "dtype": str(s.segmentation_mask.dtype)}
        ho = hol.process(rgb)
        r["holistic"] = {k: lms(getattr(ho, k)) for k in ["pose_landmarks","left_hand_landmarks","right_hand_landmarks","face_landmarks"]}
        res[name] = r
        print(name, "hands", 0 if not h.multi_hand_landmarks else len(h.multi_hand_landmarks),
              [c.classification[0].label for c in (h.multi_handedness or [])],
              "pose", po.pose_landmarks is not None, "faces", 0 if not f.multi_face_landmarks else len(f.multi_face_landmarks),
              "fd", 0 if not d.detections else len(d.detections))
json.dump(res, open(os.path.join(out, sys.argv[3] if len(sys.argv)>3 else "old_static.json"), "w"))
