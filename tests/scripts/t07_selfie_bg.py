import cv2, numpy as np, mediapipe as mp
mp_selfie_segmentation = mp.solutions.selfie_segmentation
with mp_selfie_segmentation.SelfieSegmentation(model_selection=0) as selfie_segmentation:
  image = cv2.imread("../data/portrait.jpg")
  results = selfie_segmentation.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
  condition = np.stack((results.segmentation_mask,) * 3, axis=-1) > 0.1
  bg_image = np.zeros(image.shape, dtype=np.uint8); bg_image[:] = (192, 192, 192)
  output_image = np.where(condition, image, bg_image)
  cv2.imwrite('out_t07.png', output_image)
  print("person share", round(float((results.segmentation_mask > 0.5).mean()), 2), results.segmentation_mask.dtype, results.segmentation_mask.shape)
with mp_selfie_segmentation.SelfieSegmentation(model_selection=1) as s1:
  print("landscape share", round(float((s1.process(cv2.cvtColor(cv2.imread("../data/portrait.jpg"), cv2.COLOR_BGR2RGB)).segmentation_mask > 0.5).mean()), 2))
