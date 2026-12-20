# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Add RGB preprocessing metadata to the two legacy MediaPipe Hands Lite models.

Slots follow LiteRT's schema.fbs (Model, Buffer, Metadata) and the TFLite
metadata_schema.fbs (ModelMetadata). The original tensor data stays intact.
"""

import struct

import flatbuffers
from flatbuffers.number_types import SOffsetTFlags, Uint32Flags, VOffsetTFlags
from flatbuffers.table import Table


# TFLite Model fields, numbered from zero as in schema.fbs.
_VERSION = 0
_BUFFERS = 4
_METADATA = 6
_SIGNATURE_DEFS = 7


def _field(slot):
  """Convert a field number to its byte offset in a FlatBuffers vtable."""
  return 4 + 2 * slot


def _vector(builder, offsets):
  builder.StartVector(4, len(offsets), 4)
  for offset in reversed(offsets):
    builder.PrependUOffsetTRelative(offset)
  return builder.EndVector()


def _image_metadata(num_outputs):
  """Describe the legacy RGB input range [0, 1] and each output tensor."""
  builder = flatbuffers.Builder(512)

  def table(fields):
    builder.StartObject(max(fields) + 1)
    for slot, offset in fields.items():
      builder.PrependUOffsetTRelativeSlot(slot, offset, 0)
    return builder.EndObject()

  def float_vector(value):
    builder.StartVector(4, 1, 4)
    builder.PrependFloat32(value)
    return builder.EndVector()

  # ProcessUnitOptions.NormalizationOptions: (pixel - mean) / std.
  normalization = table({0: float_vector(0), 1: float_vector(255)})
  builder.StartObject(2)
  builder.PrependUint8Slot(0, 1, 0)
  builder.PrependUOffsetTRelativeSlot(1, normalization, 0)
  unit = builder.EndObject()

  builder.StartObject(1)
  builder.PrependUint8Slot(0, 1, 0)  # ColorSpaceType.RGB
  rgb = builder.EndObject()
  builder.StartObject(2)
  builder.PrependUint8Slot(0, 2, 0)  # ContentProperties.ImageProperties
  builder.PrependUOffsetTRelativeSlot(1, rgb, 0)
  content = builder.EndObject()

  image = table({0: builder.CreateString("image"), 3: content, 4: _vector(builder, [unit])})
  outputs = [table({0: builder.CreateString(f"output_{i}")}) for i in range(num_outputs)]
  graph = table({2: _vector(builder, [image]), 3: _vector(builder, outputs)})
  root = table({3: _vector(builder, [graph])})
  builder.Finish(root, b"M001")
  return builder.Output()


def _targets(root, slot):
  """Read the absolute positions of the tables in a vector of offsets."""
  field = root.Offset(_field(slot))
  if not field:
    return []
  first = root.Vector(field)
  return [root.Indirect(first + 4 * i) for i in range(root.VectorLen(field))]


def with_normalization(model, num_outputs):
  """Rebuild the TFLite root with one additional buffer and metadata entry."""
  if model[4:8] != b"TFL3":
    raise ValueError("Expected a TFLite model.")
  root = Table(model, struct.unpack_from("<I", model)[0])
  vtable = root.Pos - root.Get(SOffsetTFlags, root.Pos)
  fields = (root.Get(VOffsetTFlags, vtable) - 4) // 2
  # Unknown fields could be scalars or offsets. Guessing can corrupt the graph.
  if fields > _SIGNATURE_DEFS + 1:
    raise ValueError("Unsupported TFLite Model fields after signature_defs.")

  buffers = _targets(root, _BUFFERS)
  metadata = _targets(root, _METADATA)
  for position in metadata:
    entry = Table(model, position)
    name = entry.Offset(_field(0))
    if name and entry.String(position + name) == b"TFLITE_METADATA":
      raise ValueError("The Lite model already contains preprocessing metadata.")

  builder = flatbuffers.Builder(len(model) + 4096)
  # The builder grows backwards. Pad after the model so its first byte is
  # aligned, then skip the four-byte length prefix of the byte vector.
  builder.Prep(16, len(model))
  start = builder.CreateByteVector(model) - 4
  buffers = [start - position for position in buffers]
  metadata = [start - position for position in metadata]

  name = builder.CreateString("TFLITE_METADATA")
  builder.StartObject(2)
  builder.PrependUOffsetTRelativeSlot(0, name, 0)
  builder.PrependUint32Slot(1, len(buffers), 0)
  metadata.append(builder.EndObject())

  data = builder.CreateByteVector(_image_metadata(num_outputs))
  builder.StartObject(1)
  builder.PrependUOffsetTRelativeSlot(0, data, 0)
  buffers.append(builder.EndObject())

  replacements = {_BUFFERS: _vector(builder, buffers), _METADATA: _vector(builder, metadata)}
  fields = max(fields, _METADATA + 1)
  builder.StartObject(fields)
  version = root.GetSlot(_field(_VERSION), 0, Uint32Flags)
  builder.PrependUint32Slot(_VERSION, version, 0)
  for slot in range(1, fields):
    field = root.Offset(_field(slot))
    if slot in replacements:
      builder.PrependUOffsetTRelativeSlot(slot, replacements[slot], 0)
    elif field:
      offset = start - root.Indirect(root.Pos + field)
      builder.PrependUOffsetTRelativeSlot(slot, offset, 0)
  builder.Finish(builder.EndObject(), b"TFL3")
  return bytes(builder.Output())
