import cv2, mediapipe as mp
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_detection:
  image = cv2.imread("../data/portrait.jpg")
  results = face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
  annotated_image = image.copy()
  for detection in results.detections:
    print('Nose tip:', mp_face_detection.get_key_point(detection, mp_face_detection.FaceKeyPoint.NOSE_TIP).x > 0)
    print('score', round(detection.score[0], 1), 'box w', round(detection.location_data.relative_bounding_box.width, 2))
    mp_drawing.draw_detection(annotated_image, detection)
  cv2.imwrite('out_t06.png', annotated_image)
with mp_face_detection.FaceDetection(model_selection=0) as fd:
  r = fd.process(cv2.cvtColor(cv2.imread("../data/portrait.jpg"), cv2.COLOR_BGR2RGB))
  print("short range found", len(r.detections or []))
