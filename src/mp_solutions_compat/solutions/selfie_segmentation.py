# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""``mediapipe.solutions.selfie_segmentation`` built on the Tasks ImageSegmenter."""

import collections

from mp_solutions_compat import _base

_Result = collections.namedtuple("SolutionOutputs", ["segmentation_mask"])
_MODELS = {0: "selfie_segmenter.tflite", 1: "selfie_segmenter_landscape.tflite"}


class SelfieSegmentation(_base.SolutionBase):
  """MediaPipe Selfie Segmentation with the same arguments and results as mediapipe 0.10.21."""

  def __init__(self, model_selection=0):
    super().__init__(static_image_mode=True)
    _base.validate_choice("model_selection", model_selection, _MODELS)
    self._model = _MODELS[model_selection]
    self._task = self._create()

  def _create(self):
    import mediapipe as mp
    vision = mp.tasks.vision
    if self._base_options is None:
      self._base_options = _base.base_options(self._model)
    return vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=self._base_options,
        running_mode=self._running_mode,
        output_confidence_masks=True,
        output_category_mask=False))

  def process(self, image):
    """Process an RGB image and return the person mask as a float32 HxW array."""
    result = self._run(_base.to_mp_image(image), "segment", "segment_for_video")
    masks = result.confidence_masks or []
    return _Result(_base.mask_to_array(masks[-1]) if masks else None)
