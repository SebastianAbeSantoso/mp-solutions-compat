import cv2, mediapipe as mp
from google.protobuf.json_format import MessageToDict
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils
cap = cv2.VideoCapture("hand.avi")
tipIds = [4, 8, 12, 16, 20]
while True:
    ok, img = cap.read()
    if not ok: break
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    if results.multi_hand_landmarks:
        for i, handLms in enumerate(results.multi_hand_landmarks):
            lmList = []
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
            label = MessageToDict(results.multi_handedness[i])['classification'][0]['label']
            fingers = [1 if lmList[t][2] < lmList[t - 2][2] else 0 for t in tipIds[1:]]
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
print(label, "fingers up", sum(fingers))
