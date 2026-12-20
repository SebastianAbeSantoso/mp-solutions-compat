# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Add RGB preprocessing metadata to the two legacy MediaPipe Hands Lite models.

Slots follow LiteRT's schema.fbs (Model, Buffer, Metadata) and the TFLite
metadata_schema.fbs (ModelMetadata). The original tensor data stays intact.
"""

import struct

import flatbuffers
from flatbuffers.number_types import Uint32Flags
from flatbuffers.table import Table


def _vector(builder, offsets):
  builder.StartVector(4, len(offsets), 4)
  for offset in reversed(offsets):
    builder.PrependUOffsetTRelative(offset)
  return builder.EndVector()


def _image_metadata(num_outputs):
  """Describe the legacy RGB input range [0, 1] and each output tensor."""
  b = flatbuffers.Builder(512)

  def table(fields):
    b.StartObject(max(fields) + 1)
    for slot, offset in fields.items():
      b.PrependUOffsetTRelativeSlot(slot, offset, 0)
    return b.EndObject()

  def float_vector(value):
    b.StartVector(4, 1, 4)
    b.PrependFloat32(value)
    return b.EndVector()

  # ProcessUnitOptions.NormalizationOptions: (pixel - mean) / std.
  normalization = table({0: float_vector(0), 1: float_vector(255)})
  b.StartObject(2)
  b.PrependUint8Slot(0, 1, 0)
  b.PrependUOffsetTRelativeSlot(1, normalization, 0)
  unit = b.EndObject()

  b.StartObject(1)
  b.PrependUint8Slot(0, 1, 0)  # ColorSpaceType.RGB
  rgb = b.EndObject()
  b.StartObject(2)
  b.PrependUint8Slot(0, 2, 0)  # ContentProperties.ImageProperties
  b.PrependUOffsetTRelativeSlot(1, rgb, 0)
  content = b.EndObject()

  image = table({0: b.CreateString("image"), 3: content, 4: _vector(b, [unit])})
  outputs = [table({0: b.CreateString(f"output_{i}")}) for i in range(num_outputs)]
  graph = table({2: _vector(b, [image]), 3: _vector(b, outputs)})
  root = table({3: _vector(b, [graph])})
  b.Finish(root, b"M001")
  return b.Output()


def with_normalization(model, num_outputs):
  """Rebuild the TFLite root with one additional buffer and metadata entry."""
  if model[4:8] != b"TFL3" or b"TFLITE_METADATA" in model:
    raise ValueError("Expected a legacy Lite model without preprocessing metadata.")
  root = Table(model, struct.unpack_from("<I", model)[0])
  b = flatbuffers.Builder(len(model) + 4096)
  b.Prep(16, 0)
  # FlatBuffers builds backwards. Subtract the vector length prefix to get
  # the end-relative offset of the original model's first byte.
  start = b.CreateByteVector(model) - 4

  def references(slot):
    field = root.Offset(4 + 2 * slot)
    if not field:
      return []
    return [start - root.Indirect(root.Vector(field) + 4 * i)
            for i in range(root.VectorLen(field))]

  buffers = references(4)
  metadata = references(6)
  name = b.CreateString("TFLITE_METADATA")
  b.StartObject(2)
  b.PrependUOffsetTRelativeSlot(0, name, 0)
  b.PrependUint32Slot(1, len(buffers), 0)
  metadata.append(b.EndObject())

  data = b.CreateByteVector(_image_metadata(num_outputs))
  b.StartObject(1)
  b.PrependUOffsetTRelativeSlot(0, data, 0)
  buffers.append(b.EndObject())

  replacements = {4: _vector(b, buffers), 6: _vector(b, metadata)}
  b.StartObject(8)
  b.PrependUint32Slot(0, root.GetSlot(4, 0, Uint32Flags), 0)
  for slot in range(1, 8):
    field = root.Offset(4 + 2 * slot)
    if slot in replacements:
      b.PrependUOffsetTRelativeSlot(slot, replacements[slot], 0)
    elif field:
      b.PrependUOffsetTRelativeSlot(slot, start - root.Indirect(root.Pos + field), 0)
  b.Finish(b.EndObject(), b"TFL3")
  return bytes(b.Output())
