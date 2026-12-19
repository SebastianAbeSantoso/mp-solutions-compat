# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Plain Python replacements for the protobuf messages that MediaPipe Solutions returned.

MediaPipe 1.x no longer ships these protos, so results are rebuilt with plain
Python objects that keep the same attribute names: ``hand.landmark[8].x``,
``detection.location_data.relative_bounding_box.xmin``,
``handedness.classification[0].label`` and so on. ``HasField`` is supported for
the optional fields that old code checks (``visibility`` and ``presence``).
"""
from __future__ import annotations

from typing import Any, Iterable, List, Optional


class _Message:
  _fields: tuple = ()
  _optional: tuple = ()

  def HasField(self, name: str) -> bool:  # noqa: N802 - protobuf method name.
    if name in self._optional:
      return getattr(self, "_has_" + name, False)
    if name in self._fields:
      v = getattr(self, name)
      return v is not None and not (isinstance(v, list) and not v)
    raise ValueError(f'Protocol message has no "{name}" field.')

  def ListFields(self):  # noqa: N802 - protobuf method name.
    return [(n, getattr(self, n)) for n in self._fields + self._optional
            if self.HasField(n)]

  def to_dict(self) -> dict:
    """Return a dict shaped like ``google.protobuf.json_format.MessageToDict`` output."""
    out = {}
    for name, value in self.ListFields():
      key = _camel(name)
      if isinstance(value, list):
        out[key] = [v.to_dict() if isinstance(v, _Message) else v for v in value]
      elif isinstance(value, _Message):
        out[key] = value.to_dict()
      else:
        out[key] = value
    return out

  def __eq__(self, other):
    return type(self) is type(other) and self.ListFields() == other.ListFields()

  def __repr__(self):
    parts = []
    for name, value in self.ListFields():
      if isinstance(value, list):
        for v in value:
          parts.append(f"{name} {{\n{_indent(repr(v))}}}" if isinstance(v, _Message) else f"{name}: {v!r}")
      elif isinstance(value, _Message):
        parts.append(f"{name} {{\n{_indent(repr(value))}}}")
      else:
        parts.append(f"{name}: {_fmt(value)}")
    return "\n".join(parts) + ("\n" if parts else "")

  __str__ = __repr__


def _fmt(value) -> str:
  if isinstance(value, bool):
    return "true" if value else "false"
  if isinstance(value, float):
    return "%.9g" % value
  if isinstance(value, str):
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'
  return str(value)


def _camel(name: str) -> str:
  head, *rest = name.split("_")
  return head + "".join(p.title() for p in rest)


def _indent(text: str) -> str:
  return "".join("  " + line + "\n" for line in text.splitlines())


class _Point(_Message):
  _fields = ("x", "y", "z")
  _optional = ("visibility", "presence")

  def __init__(self, x=0.0, y=0.0, z=0.0, visibility=None, presence=None):
    self.x = float(x)
    self.y = float(y)
    self.z = float(z)
    self._has_visibility = visibility is not None
    self._has_presence = presence is not None
    self.visibility = float(visibility) if visibility is not None else 0.0
    self.presence = float(presence) if presence is not None else 0.0

  def HasField(self, name):  # noqa: N802 - protobuf method name.
    if name in ("x", "y", "z"):
      return True
    return super().HasField(name)


class NormalizedLandmark(_Point):
  """x and y are in [0, 1] relative to the image; z is relative depth."""


class Landmark(_Point):
  """World coordinates in meters."""


class _LandmarkListBase(_Message):
  _fields = ("landmark",)
  _item = _Point

  def __init__(self, landmark: Optional[Iterable] = None):
    self.landmark: List = list(landmark or [])

  def __len__(self):
    # Protobuf messages have no len(); len(hand) is a convenience on top of
    # len(hand.landmark), which old code uses.
    return len(self.landmark)

  @classmethod
  def from_tasks(cls, points, keep: Optional[int] = None, presence: bool = True):
    pts = points if keep is None else points[:keep]
    return cls(cls._item(p.x, p.y, p.z, p.visibility, p.presence if presence else None)
               for p in pts)


class NormalizedLandmarkList(_LandmarkListBase):
  _item = NormalizedLandmark


class LandmarkList(_LandmarkListBase):
  _item = Landmark


class Classification(_Message):
  _fields = ("index", "score", "label", "display_name")

  def __init__(self, index=0, score=0.0, label="", display_name=""):
    self.index = int(index)
    self.score = float(score)
    self.label = label or ""
    self.display_name = display_name or ""

  def HasField(self, name):  # noqa: N802 - protobuf method name.
    if name == "display_name":
      return bool(self.display_name)
    if name in ("index", "score", "label"):
      return True
    return super().HasField(name)


class ClassificationList(_Message):
  _fields = ("classification",)

  def __init__(self, classification: Optional[Iterable[Classification]] = None):
    self.classification = list(classification or [])


class RelativeBoundingBox(_Message):
  _fields = ("xmin", "ymin", "width", "height")

  def __init__(self, xmin=0.0, ymin=0.0, width=0.0, height=0.0):
    self.xmin, self.ymin = float(xmin), float(ymin)
    self.width, self.height = float(width), float(height)

  def HasField(self, name):  # noqa: N802 - protobuf method name.
    return name in self._fields or super().HasField(name)


class RelativeKeypoint(_Message):
  _fields = ("x", "y")

  def __init__(self, x=0.0, y=0.0):
    self.x, self.y = float(x), float(y)

  def HasField(self, name):  # noqa: N802 - protobuf method name.
    return name in self._fields or super().HasField(name)


class LocationData(_Message):
  # Same numbers as the old LocationData.Format enum.
  GLOBAL = 0
  BOUNDING_BOX = 1
  RELATIVE_BOUNDING_BOX = 2
  MASK = 3
  _fields = ("format", "relative_bounding_box", "relative_keypoints")

  def __init__(self, relative_bounding_box=None, relative_keypoints=None):
    self.format = LocationData.RELATIVE_BOUNDING_BOX
    self.relative_bounding_box = relative_bounding_box or RelativeBoundingBox()
    self.relative_keypoints = list(relative_keypoints or [])

  def HasField(self, name):  # noqa: N802 - protobuf method name.
    if name == "format":
      return True
    if name == "relative_bounding_box":
      return self.relative_bounding_box is not None
    return super().HasField(name)

  def to_dict(self):
    d = super().to_dict()
    d["format"] = "RELATIVE_BOUNDING_BOX"
    return d


class Detection(_Message):
  _fields = ("label_id", "score", "location_data")

  def __init__(self, score: float, location_data: LocationData):
    self.label_id = [0]
    self.score = [float(score)]
    self.location_data = location_data

  def HasField(self, name):  # noqa: N802 - protobuf method name.
    if name == "location_data":
      return True
    return super().HasField(name)


def message_to_dict(message: Any, **_kwargs) -> dict:
  """Return ``MessageToDict`` output for a result object from this package.

  Extra keyword arguments that ``MessageToDict`` takes are accepted and ignored.
  """
  return message.to_dict()
