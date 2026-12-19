import cv2, mediapipe as mp, glob
hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2)
for f in sorted(glob.glob("../data/*hands.jpg")):
  r = hands.process(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB))
  labels = sorted(h.classification[0].label for h in r.multi_handedness)
  idx = sorted(h.classification[0].index for h in r.multi_handedness)
  print(f.split("/")[-1], labels, idx, len(r.multi_hand_world_landmarks[0].landmark))
hands.close()
