import cv2, mediapipe as mp
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_face_mesh = mp.solutions.face_mesh
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)
with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5) as face_mesh:
  image = cv2.imread("../data/portrait.jpg")
  results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
  annotated_image = image.copy()
  for face_landmarks in results.multi_face_landmarks:
    print('landmarks:', len(face_landmarks.landmark))
    mp_drawing.draw_landmarks(image=annotated_image, landmark_list=face_landmarks,
        connections=mp_face_mesh.FACEMESH_TESSELATION, landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
    mp_drawing.draw_landmarks(image=annotated_image, landmark_list=face_landmarks,
        connections=mp_face_mesh.FACEMESH_CONTOURS, landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())
    mp_drawing.draw_landmarks(image=annotated_image, landmark_list=face_landmarks,
        connections=mp_face_mesh.FACEMESH_IRISES, landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())
  cv2.imwrite('out_t05.png', annotated_image)
with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False) as fm:
  cap = cv2.VideoCapture("face.avi"); k = 0
  while True:
    ok, f = cap.read()
    if not ok: break
    r = fm.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    if r.multi_face_landmarks: k = len(r.multi_face_landmarks[0].landmark)
  print("video landmarks:", k)
