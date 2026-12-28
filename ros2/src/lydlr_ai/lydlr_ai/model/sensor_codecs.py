# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Countable codecs for LiDAR, IMU, and audio.

Camera uses the vision codec. These helpers cover the other original-goal
modalities with temporal residuals, uniform quantization, and packed int16
symbols. Rate is the payload length. A 512-byte rANS table would dominate
these short vectors, so the wire format stays raw int16.
"""

from __future__ import annotations

import struct
import zlib
from typing import Optional, Tuple

import numpy as np

_HEAD = struct.Struct("<4sBBfI")  # magic, ver, flags, qstep, n
_FLAG_DELTA = 1
_FLAG_ZLIB = 2
VERSION = 1

LIDAR_MAGIC = b"LLDR"
IMU_MAGIC = b"LIMU"
AUDIO_MAGIC = b"LAUD"


def qstep_from_level(level: float, *, fine: float, coarse: float) -> float:
    """Map compression level in [0.1, 0.98] onto a quantization step."""
    x = float(np.clip(level, 0.1, 0.98))
    t = (x - 0.1) / 0.88
    return float(fine + t * (coarse - fine))


def _as_f32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(-1)


def _quantize(vec: np.ndarray, qstep: float) -> np.ndarray:
    q = np.rint(vec / max(float(qstep), 1e-8))
    return np.clip(q, -32767, 32767).astype(np.int16)


def _pack(magic: bytes, flags: int, qstep: float, symbols: np.ndarray) -> bytes:
    raw = np.asarray(symbols, dtype="<i2").tobytes()
    blob = raw
    use_flags = int(flags)
    packed = zlib.compress(raw, level=6)
    if len(packed) < len(raw):
        blob = packed
        use_flags |= _FLAG_ZLIB
    return _HEAD.pack(magic, VERSION, use_flags, float(qstep), int(symbols.size)) + blob


def _unpack(payload: bytes, magic: bytes) -> Tuple[int, float, np.ndarray]:
    if len(payload) < _HEAD.size:
        raise ValueError("truncated sensor payload")
    got, ver, flags, qstep, n = _HEAD.unpack_from(payload, 0)
    if got != magic:
        raise ValueError(f"bad sensor magic {got!r}")
    if int(ver) != VERSION:
        raise ValueError(f"unsupported sensor codec version {ver}")
    blob = payload[_HEAD.size :]
    raw = zlib.decompress(blob) if (int(flags) & _FLAG_ZLIB) else blob
    symbols = np.frombuffer(raw, dtype="<i2")
    if int(symbols.size) != int(n):
        raise ValueError(f"sensor symbol count {symbols.size} != {n}")
    return int(flags), float(qstep), symbols.astype(np.int16)


def encode_lidar(
    curr: np.ndarray,
    prev: Optional[np.ndarray] = None,
    *,
    qstep: float = 0.02,
) -> Tuple[bytes, np.ndarray]:
    x = _as_f32(curr)
    flags = 0
    pred = np.zeros_like(x)
    if prev is not None:
        p = _as_f32(prev)
        if p.size == x.size:
            pred = p
            flags |= _FLAG_DELTA
    q = _quantize(x - pred, qstep)
    recon = pred + q.astype(np.float32) * float(qstep)
    return _pack(LIDAR_MAGIC, flags, qstep, q), recon.astype(np.float32)


def sensor_uses_delta(payload: bytes, magic: bytes) -> bool:
    flags, _, _ = _unpack(payload, magic)
    return bool(flags & _FLAG_DELTA)


def decode_lidar(payload: bytes, prev: Optional[np.ndarray] = None) -> np.ndarray:
    flags, qstep, q = _unpack(payload, LIDAR_MAGIC)
    resid = q.astype(np.float32) * float(qstep)
    if flags & _FLAG_DELTA:
        if prev is None:
            raise ValueError("lidar delta payload needs previous reconstruction")
        pred = _as_f32(prev)
        if pred.size != resid.size:
            raise ValueError("lidar previous reconstruction length mismatch")
        return (pred + resid).astype(np.float32)
    return resid.astype(np.float32)


def encode_imu(
    curr: np.ndarray,
    prev: Optional[np.ndarray] = None,
    *,
    qstep: float = 0.001,
) -> Tuple[bytes, np.ndarray]:
    x = _as_f32(curr)[:6]
    if x.size < 6:
        x = np.pad(x, (0, 6 - x.size))
    flags = 0
    pred = np.zeros(6, dtype=np.float32)
    if prev is not None:
        p = _as_f32(prev)[:6]
        if p.size < 6:
            p = np.pad(p, (0, 6 - p.size))
        pred = p.astype(np.float32)
        flags |= _FLAG_DELTA
    q = _quantize(x - pred, qstep)
    recon = pred + q.astype(np.float32) * float(qstep)
    return _pack(IMU_MAGIC, flags, qstep, q), recon.astype(np.float32)


def decode_imu(payload: bytes, prev: Optional[np.ndarray] = None) -> np.ndarray:
    flags, qstep, q = _unpack(payload, IMU_MAGIC)
    resid = q.astype(np.float32) * float(qstep)
    if flags & _FLAG_DELTA:
        if prev is None:
            raise ValueError("imu delta payload needs previous reconstruction")
        pred = _as_f32(prev)[:6]
        if pred.size < 6:
            pred = np.pad(pred, (0, 6 - pred.size))
        return (pred + resid).astype(np.float32)
    return resid.astype(np.float32)


def encode_audio(
    curr: np.ndarray,
    prev: Optional[np.ndarray] = None,
    *,
    qstep: float = 0.002,
) -> Tuple[bytes, np.ndarray]:
    x = _as_f32(curr)
    flags = 0
    pred = np.zeros_like(x)
    if prev is not None:
        p = _as_f32(prev)
        if p.size == x.size:
            pred = p
            flags |= _FLAG_DELTA
    q = _quantize(x - pred, qstep)
    recon = pred + q.astype(np.float32) * float(qstep)
    return _pack(AUDIO_MAGIC, flags, qstep, q), recon.astype(np.float32)


def decode_audio(payload: bytes, prev: Optional[np.ndarray] = None) -> np.ndarray:
    flags, qstep, q = _unpack(payload, AUDIO_MAGIC)
    resid = q.astype(np.float32) * float(qstep)
    if flags & _FLAG_DELTA:
        if prev is None:
            raise ValueError("audio delta payload needs previous reconstruction")
        pred = _as_f32(prev)
        if pred.size != resid.size:
            raise ValueError("audio previous reconstruction length mismatch")
        return (pred + resid).astype(np.float32)
    return resid.astype(np.float32)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    x = _as_f32(a)
    y = _as_f32(b)
    n = min(x.size, y.size)
    if n <= 0:
        return 0.0
    d = x[:n] - y[:n]
    return float(np.sqrt(np.mean(d * d)))


def snr_db(ref: np.ndarray, recon: np.ndarray) -> float:
    x = _as_f32(ref)
    y = _as_f32(recon)
    n = min(x.size, y.size)
    if n <= 0:
        return 99.0
    err = x[:n] - y[:n]
    sig = float(np.mean(x[:n] * x[:n]))
    noise = float(np.mean(err * err))
    if noise <= 1e-18:
        return 99.0
    if sig <= 1e-18:
        return 0.0
    return float(10.0 * np.log10(sig / noise))
