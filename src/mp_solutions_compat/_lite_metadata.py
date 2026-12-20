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


def _check_span(size, offset, length, label):
  if offset < 0 or length < 0 or offset + length > size:
    raise ValueError(f"Malformed TFLite model: {label} is out of bounds.")


def _read_uoffset(model, pos, label):
  size = len(model)
  _check_span(size, pos, 4, label)
  rel = struct.unpack_from("<I", model, pos)[0]
  target = pos + rel
  _check_span(size, target, 4, label)
  return target


def _read_table(model, pos, label):
  size = len(model)
  _check_span(size, pos, 4, label)
  vtable = pos - struct.unpack_from("<i", model, pos)[0]
  _check_span(size, vtable, 4, f"{label} vtable")
  vtable_size, table_size = struct.unpack_from("<HH", model, vtable)
  if vtable_size < 4 or vtable_size % 2 != 0:
    raise ValueError(f"Malformed TFLite model: {label} vtable size is invalid.")
  _check_span(size, vtable, vtable_size, f"{label} vtable")
  if table_size < 4:
    raise ValueError(f"Malformed TFLite model: {label} table size is invalid.")
  _check_span(size, pos, table_size, label)
  return Table(model, pos), table_size, (vtable_size - 4) // 2


def _check_field(table, table_size, slot, width, label):
  field = table.Offset(_field(slot))
  if not field:
    return 0
  if field < 4 or field + width > table_size:
    raise ValueError(f"Malformed TFLite model: {label} field is out of bounds.")
  return field


def _targets(model, root, root_size, slot, label):
  """Read the validated positions of the tables in a vector of offsets."""
  field = _check_field(root, root_size, slot, 4, label)
  if not field:
    return []
  vec_pos = _read_uoffset(model, root.Pos + field, label)
  count = struct.unpack_from("<I", model, vec_pos)[0]
  _check_span(len(model), vec_pos + 4, 4 * count, label)
  return [_read_uoffset(model, vec_pos + 4 + 4 * i, f"{label} element")
          for i in range(count)]


def with_normalization(model, num_outputs):
  """Rebuild the TFLite root with one additional buffer and metadata entry."""
  if isinstance(model, memoryview):
    model = model.tobytes()
  if not isinstance(model, (bytes, bytearray)) or len(model) < 8 or model[4:8] != b"TFL3":
    raise ValueError("Expected a TFLite model.")
  try:
    root_pos = struct.unpack_from("<I", model, 0)[0]
    root, root_size, fields = _read_table(model, root_pos, "root")
    # Unknown fields could be scalars or offsets. Guessing can corrupt the graph.
    if fields > _SIGNATURE_DEFS + 1:
      raise ValueError("Unsupported TFLite Model fields after signature_defs.")
    _check_field(root, root_size, _VERSION, 4, "version")

    buffers = _targets(model, root, root_size, _BUFFERS, "buffers")
    metadata = _targets(model, root, root_size, _METADATA, "metadata")
    for position in metadata:
      entry, entry_size, _ = _read_table(model, position, "metadata entry")
      name = _check_field(entry, entry_size, 0, 4, "metadata name")
      if name:
        str_pos = _read_uoffset(model, position + name, "metadata name")
        str_len = struct.unpack_from("<I", model, str_pos)[0]
        _check_span(len(model), str_pos + 4, str_len, "metadata name")
        if bytes(model[str_pos + 4 : str_pos + 4 + str_len]) == b"TFLITE_METADATA":
          raise ValueError("The Lite model already contains preprocessing metadata.")

    preserved = {}
    for slot in range(1, fields):
      if slot in (_BUFFERS, _METADATA):
        continue
      field = _check_field(root, root_size, slot, 4, f"root slot {slot}")
      if field:
        preserved[slot] = _read_uoffset(model, root.Pos + field, f"root slot {slot}")
  except (struct.error, IndexError) as exc:
    raise ValueError(f"Malformed TFLite model: {exc}") from exc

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
    if slot in replacements:
      builder.PrependUOffsetTRelativeSlot(slot, replacements[slot], 0)
    elif slot in preserved:
      builder.PrependUOffsetTRelativeSlot(slot, start - preserved[slot], 0)
  builder.Finish(builder.EndObject(), b"TFL3")
  return bytes(builder.Output())
