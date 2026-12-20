# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Startup hook, run from mp_solutions_compat.pth when Python starts.

It lives outside the package so that starting Python does not import mediapipe.
It adds an import hook that waits for two modules:

- ``mediapipe``: once it is imported, ``mp_solutions_compat.install()`` runs.
- ``google.protobuf.json_format``: once it is imported, ``MessageToDict`` and
  ``MessageToJson`` learn to handle this package's result objects, so they work
  even when the script imports them before ``mediapipe``.

Nothing else is imported early. Set MP_SOLUTIONS_COMPAT_AUTO=0 to turn it off.
"""
import importlib.abc
import json
import os
import sys

_WATCHED = ("mediapipe", "google.protobuf.json_format")


def _is_compat_message(obj):
  return type(obj).__module__ == "mp_solutions_compat._types"


def patch_json_format(json_format):
  """Make ``MessageToDict`` and ``MessageToJson`` accept this package's result objects.

  Real protobuf messages go to the original functions unchanged.
  """
  if getattr(json_format, "_mp_solutions_compat", False):
    return
  import inspect
  from functools import wraps
  orig_dict, orig_json = json_format.MessageToDict, json_format.MessageToJson
  # Protobuf versions differ in the order of the optional arguments.
  dict_signature = inspect.signature(orig_dict)
  json_signature = inspect.signature(orig_json)

  @wraps(orig_dict)
  def MessageToDict(message, *args, **kwargs):  # noqa: N802 - protobuf function name.
    if _is_compat_message(message):
      if args:
        kwargs = dict_signature.bind(message, *args, **kwargs).arguments
      return message.to_dict(kwargs.get("preserving_proto_field_name", False))
    return orig_dict(message, *args, **kwargs)

  @wraps(orig_json)
  def MessageToJson(message, *args, **kwargs):  # noqa: N802 - protobuf function name.
    if _is_compat_message(message):
      if args:
        kwargs = json_signature.bind(message, *args, **kwargs).arguments
      data = message.to_dict(kwargs.get("preserving_proto_field_name", False))
      return json.dumps(data, indent=kwargs.get("indent", 2),
                        sort_keys=kwargs.get("sort_keys", False),
                        ensure_ascii=kwargs.get("ensure_ascii", True))
    return orig_json(message, *args, **kwargs)

  json_format.MessageToDict = MessageToDict
  json_format.MessageToJson = MessageToJson
  json_format._mp_solutions_compat = True


def _after_import(fullname, module):
  if fullname == "mediapipe":
    import mp_solutions_compat
    mp_solutions_compat.install()
  else:
    patch_json_format(module)


class _Finder(importlib.abc.MetaPathFinder):

  def __init__(self):
    self._pending = set(_WATCHED)

  def find_spec(self, fullname, path, target=None):
    if fullname not in self._pending:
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
      self._pending.discard(fullname)
      if not self._pending:
        try:
          sys.meta_path.remove(self)
        except ValueError:
          pass  # The other watched import may have removed the finder already.
      try:
        _after_import(fullname, module)
      except Exception as e:  # noqa: BLE001 - never break the user's import.
        import warnings
        warnings.warn(f"mp_solutions_compat could not install: {e}", stacklevel=2)

    loader.exec_module = exec_module
    return spec


def _setup():
  auto = os.environ.get("MP_SOLUTIONS_COMPAT_AUTO", "1").strip().lower()
  if auto in ("", "0", "false", "no", "off"):
    return
  finder = _Finder()
  for name in _WATCHED:
    if name in sys.modules:
      finder._pending.discard(name)
  if finder._pending:
    sys.meta_path.insert(0, finder)


_setup()
