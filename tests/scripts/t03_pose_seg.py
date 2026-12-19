import cv2, numpy as np, mediapipe as mp
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_pose = mp.solutions.pose
BG_COLOR = (192, 192, 192)
with mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=True, min_detection_confidence=0.5) as pose:
  image = cv2.imread("../data/pose.jpg")
  image_height, image_width, _ = image.shape
  results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
  print(f'Nose coordinates: ('
        f'{results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE].x * image_width:.1f}, '
        f'{results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE].y * image_height:.1f})')
  annotated_image = image.copy()
  condition = np.stack((results.segmentation_mask,) * 3, axis=-1) > 0.1
  bg_image = np.zeros(image.shape, dtype=np.uint8)
  bg_image[:] = BG_COLOR
  annotated_image = np.where(condition, annotated_image, bg_image)
  mp_drawing.draw_landmarks(annotated_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
      landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())
  cv2.imwrite('out_t03.png', annotated_image)
  print("world hip z", round(results.pose_world_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP].z, 2))
