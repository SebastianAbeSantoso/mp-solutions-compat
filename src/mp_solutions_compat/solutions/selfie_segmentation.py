# Copyright 2026 The mp-solutions-compat authors. Apache-2.0.
"""mp.solutions.selfie_segmentation on top of the Tasks ImageSegmenter."""
from mp_solutions_compat import _base

_Result = _base.make_result("SolutionOutputs", ["segmentation_mask"])
_MODELS = {0: "selfie_segmenter.tflite", 1: "selfie_segmenter_landscape.tflite"}


class SelfieSegmentation(_base.SolutionBase):
  """MediaPipe Selfie Segmentation, same arguments and results as mediapipe 0.10.21."""

  def __init__(self, model_selection=0):
    super().__init__(static_image_mode=True)
    if model_selection not in _MODELS:
      raise ValueError("model_selection must be 0 or 1.")
    self._model = _MODELS[model_selection]
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    V = mp.tasks.vision
    return V.ImageSegmenter.create_from_options(V.ImageSegmenterOptions(
        base_options=_base.base_options(self._model),
        running_mode=self._running_mode,
        output_confidence_masks=True,
        output_category_mask=False))

  def process(self, image):
    r = self._run(_base.to_mp_image(image), "segment", "segment_for_video")
    masks = r.confidence_masks or []
    return _Result(_base.mask_to_array(masks[-1]) if masks else None)
