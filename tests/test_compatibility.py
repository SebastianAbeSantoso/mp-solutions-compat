# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility tests that do not require downloading models."""
import inspect
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mp_solutions_compat import _install_format_aliases, _types, config
from mp_solutions_compat.solutions import drawing_utils as drawing


class DrawingTests(unittest.TestCase):
  def test_specs_are_mutable_but_not_shared_defaults(self):
    spec = drawing.DrawingSpec()
    spec.thickness = 7
    for function in (drawing.draw_detection, drawing.draw_landmarks,
                     drawing.draw_axis, drawing.plot_landmarks):
      for param in inspect.signature(function).parameters.values():
        self.assertNotIsInstance(param.default, drawing.DrawingSpec)

  def test_explicit_none_disables_landmarks_and_connections(self):
    canvas = np.zeros((100, 100, 3), np.uint8)
    points = [_types.NormalizedLandmark(x, 0.5) for x in (0.2, 0.8)]
    drawing.draw_landmarks(canvas, points, [(0, 1)], None, None)
    self.assertFalse(canvas.any())
    drawing.draw_landmarks(canvas, points, [(0, 1)])
    self.assertTrue(canvas[50, 50].any())

  def test_keypoint_outside_image(self):
    location = _types.LocationData(relative_keypoints=[_types.RelativeKeypoint(-0.05, 0.5)])
    location.relative_bounding_box = None
    with patch.object(config, "drawing_fixes", True):
      canvas = np.zeros((100, 100, 3), np.uint8)
      drawing.draw_detection(canvas, _types.Detection(0.9, location))
      self.assertFalse(canvas.any())

  def test_partial_box_has_visible_edges_without_origin_artifact(self):
    location = _types.LocationData(_types.RelativeBoundingBox(-0.1, 0.2, 0.5, 0.5))
    with patch.object(config, "drawing_fixes", True):
      canvas = np.zeros((100, 100, 3), np.uint8)
      drawing.draw_detection(canvas, _types.Detection(0.9, location))
      self.assertFalse(canvas[:10, :10].any())
      self.assertTrue(canvas[20, 10].any())
      self.assertTrue(canvas[40, 40].any())


class FrameworkTests(unittest.TestCase):
  def setUp(self):
    modules = patch.dict(sys.modules)
    modules.start()
    self.addCleanup(modules.stop)
    for name in list(sys.modules):
      if name == "mediapipe.framework" or name.startswith("mediapipe.framework."):
        del sys.modules[name]
    self.mp = types.ModuleType("mediapipe")
    self.mp.__path__ = []
    sys.modules["mediapipe"] = self.mp

  def test_loaded_framework_missing_formats(self):
    fw = types.ModuleType("mediapipe.framework")
    fw.__path__ = []
    sys.modules[fw.__name__] = fw
    _install_format_aliases(self.mp)
    self.assertIs(self.mp.framework, fw)
    self.assertIs(fw.formats.landmark_pb2, _types)

  def test_preserve_importable_native_modules(self):
    with tempfile.TemporaryDirectory() as root:
      self.mp.__path__ = [root]
      package = Path(root) / "framework" / "formats"
      package.mkdir(parents=True)
      (package.parent / "__init__.py").touch()
      (package / "__init__.py").touch()
      (package / "landmark_pb2.py").write_text("native = True")
      _install_format_aliases(self.mp)
      _install_format_aliases(self.mp)
      self.assertTrue(self.mp.framework.formats.landmark_pb2.native)
      self.assertIs(self.mp.framework.formats.detection_pb2, _types)

  def test_native_import_failure_is_not_masked(self):
    with tempfile.TemporaryDirectory() as root:
      self.mp.__path__ = [root]
      package = Path(root) / "framework"
      package.mkdir()
      (package / "__init__.py").write_text("import missing_framework_dependency")
      with self.assertRaises(ModuleNotFoundError) as error:
        _install_format_aliases(self.mp)
      self.assertEqual(error.exception.name, "missing_framework_dependency")
