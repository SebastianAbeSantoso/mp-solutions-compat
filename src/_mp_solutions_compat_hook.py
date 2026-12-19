# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Startup hook, run from mp_solutions_compat.pth when Python starts. It lives outside the
package so that starting Python does not import mediapipe.

It adds an import hook that waits for ``mediapipe`` to be imported and then
calls ``mp_solutions_compat.install()``. Nothing else is imported early.
Set MP_SOLUTIONS_COMPAT_AUTO=0 to turn it off.
"""
import importlib.abc
import os
import sys


class _Finder(importlib.abc.MetaPathFinder):

  def find_spec(self, fullname, path, target=None):
    if fullname != "mediapipe":
      return None
    for finder in sys.meta_path:
      if finder is self:
        continue
      find = getattr(finder, "find_spec", None)
      spec = find(fullname, path, target) if find else None
      if spec is not None:
        break
    else:
      return None
    loader = spec.loader
    if loader is None or not hasattr(loader, "exec_module"):
      return spec
    orig = loader.exec_module

    def exec_module(module):
      orig(module)
      try:
        sys.meta_path.remove(self)
      except ValueError:
        pass
      try:
        import mp_solutions_compat
        mp_solutions_compat.install()
      except Exception as e:  # noqa: BLE001 - never break the user's import.
        import warnings
        warnings.warn(f"mp_solutions_compat could not install: {e}", stacklevel=2)

    loader.exec_module = exec_module
    return spec


def _setup():
  if os.environ.get("MP_SOLUTIONS_COMPAT_AUTO", "1") == "0":
    return
  if "mediapipe" in sys.modules:
    return
  sys.meta_path.insert(0, _Finder())


_setup()
