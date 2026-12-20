# Copyright 2026 The mp-solutions-compat authors.
# SPDX-License-Identifier: Apache-2.0
"""Find or download the MediaPipe Tasks model files and check their SHA-256."""

import hashlib
import os
import pathlib
import shutil
import tempfile
import threading
import urllib.request

from mp_solutions_compat.config import env_flag

_BASE = "https://storage.googleapis.com/mediapipe-models/"
_ASSETS = "https://storage.googleapis.com/mediapipe-assets/"

# name -> (relative model path or absolute asset URL, SHA-256 of the tested version)
MODELS = {
    "palm_detection_lite.tflite": (_ASSETS + "palm_detection_lite.tflite",
                                   "e9a4aaddf90dda56a87235303cf00e4c2d3fb28725f68fd88772997dac905c18"),
    "hand_landmark_lite.tflite": (_ASSETS + "hand_landmark_lite.tflite",
                                  "d7fde8ac11f8ce03f8663775bfc323f4fc9f2a38062b4f4efa142874ef5b2a48"),
    "hand_landmarker.task": ("hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
                             "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"),
    "pose_landmarker_lite.task": ("pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
                                  "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"),
    "pose_landmarker_full.task": ("pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
                                  "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"),
    "pose_landmarker_heavy.task": ("pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
                                   "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"),
    "face_landmarker.task": ("face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
                             "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
    "blaze_face_short_range.tflite": ("face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
                                      "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"),
    "blaze_face_full_range.tflite": ("face_detector/blaze_face_full_range/float16/latest/blaze_face_full_range.tflite",
                                     "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"),
    "selfie_segmenter.tflite": ("image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
                                "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b"),
    "selfie_segmenter_landscape.tflite": ("image_segmenter/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
                                          "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e"),
    "holistic_landmarker.task": ("holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task",
                                 "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"),
}


def cache_dir() -> pathlib.Path:
  """Return the model folder: MP_SOLUTIONS_COMPAT_MODELS, else ~/.cache/mp_solutions_compat."""
  env = os.environ.get("MP_SOLUTIONS_COMPAT_MODELS")
  if env:
    return pathlib.Path(env).expanduser()
  base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
  return pathlib.Path(base) / "mp_solutions_compat"


def _sha256(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def file_fingerprint(path: pathlib.Path):
  """Return a resolved path and (mtime_ns, size) fingerprint for cache keys."""
  resolved = path.resolve()
  stat = resolved.stat()
  return resolved, (stat.st_mtime_ns, stat.st_size)


_verified = {}
_verified_lock = threading.Lock()


def _allow_new_models():
  return env_flag("MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS")


def _verify_digest(path: pathlib.Path, name: str, digest: str) -> bool:
  got = _sha256(path)
  if got == digest:
    return True
  if _allow_new_models():
    return False
  raise RuntimeError(
      f"{path} has SHA-256 {got}, expected {digest} for {name}. The file may be damaged, "
      "or Google may have published a new version. Delete it to download again, or set "
      "MP_SOLUTIONS_COMPAT_ALLOW_NEW_MODELS=1 to accept it.")


def _check(path: pathlib.Path, name: str, digest: str) -> None:
  """Check a model file's SHA-256 once per file version per process."""
  resolved, fingerprint = file_fingerprint(path)
  expected = (digest, fingerprint)
  with _verified_lock:
    if _verified.get(resolved) == expected:
      return
  try:
    matched = _verify_digest(resolved, name, digest)
  except RuntimeError:
    with _verified_lock:
      _verified.pop(resolved, None)
    raise
  with _verified_lock:
    if matched:
      _verified[resolved] = expected
    else:
      _verified.pop(resolved, None)


def model_path(name: str) -> str:
  """Return a local path to the model, downloading it once if needed."""
  if name not in MODELS:
    raise KeyError(f"Unknown model {name!r}")
  rel, digest = MODELS[name]
  url = rel if rel.startswith("https://") else _BASE + rel
  target = cache_dir() / name
  if target.exists():
    _check(target, name, digest)
    return str(target)
  if env_flag("MP_SOLUTIONS_COMPAT_OFFLINE"):
    raise FileNotFoundError(
        f"{name} is not in {cache_dir()} and MP_SOLUTIONS_COMPAT_OFFLINE is set. "
        f"Download {url} and put it there.")
  target.parent.mkdir(parents=True, exist_ok=True)
  fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
  os.close(fd)
  try:
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as f:
      shutil.copyfileobj(response, f)
    matched = _verify_digest(pathlib.Path(tmp), name, digest)
    os.replace(tmp, target)
    resolved, fingerprint = file_fingerprint(target)
    with _verified_lock:
      if matched:
        _verified[resolved] = (digest, fingerprint)
      else:
        _verified.pop(resolved, None)
  finally:
    if os.path.exists(tmp):
      os.remove(tmp)
  return str(target)
