# Other import styles seen in old code.
from mediapipe.python.solutions import drawing_utils as du
from mediapipe.python.solutions import hands as mph
import mediapipe.solutions.pose as mpp
from mediapipe.framework.formats import landmark_pb2
import mediapipe as mp, cv2, numpy as np
print(mph.HandLandmark.INDEX_FINGER_TIP == 8, mpp.PoseLandmark.NOSE == 0, len(mp.solutions.hands.HAND_CONNECTIONS))
lst = landmark_pb2.NormalizedLandmarkList()
lst.landmark.extend([landmark_pb2.NormalizedLandmark(x=0.1 * i, y=0.5, z=0) for i in range(1, 6)])
img = np.zeros((100, 100, 3), np.uint8)
du.draw_landmarks(img, lst, [(0, 1), (1, 2)])
print("drawn pixels", int((img > 0).any(axis=2).sum()) > 0)
try:
  mp.solutions.hands.Hands().process(np.zeros((10, 10), np.uint8))
except ValueError as e:
  print("ValueError ok")
