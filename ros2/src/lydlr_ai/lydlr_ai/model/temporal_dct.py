# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Vision codec: temporal residual + 8x8 DCT + countable rANS bits.

Image-only clips have no LiDAR/IMU/audio, so the multimodal network cannot
be the rate path. This coder is the Lydlr vision operating point: predict
from the previous reconstruction, transform the residual in YCbCr, apply a
mild frequency-weighted quantizer, subsample chroma 4:2:0, and entropy-code
the symbols. Rate is the length of the self-describing payload.

Version 4 (current encode): spatial intra on keyframes, skip all-zero 8x8
blocks, clip-safe quantization so the ±127 alphabet is never saturated.
Version 3 payloads (YCbCr 4:2:0, grey-predicted I-frames) still decode.
Version 2 payloads (YCbCr full-res) still decode.
Version 1 payloads (RGB, uniform qstep) still decode.
"""

from __future__ import annotations

import struct
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lydlr_ai.model.entropy_coder import rans_decode, rans_encode

MAGIC = b"LDCT"
VERSION = 4
VERSION_CHROMA420 = 3
VERSION_YCBCR_FULL = 2
VERSION_RGB_UNIFORM = 1
_HEAD = struct.Struct("<4sBBfHHH")  # magic, ver, flags, qstep, n, h, w
_NSYM = struct.Struct("<I")  # v4 coded-symbol count
_BLOCK = 8
_FLAG_INTRA = 1

_K = np.arange(8, dtype=np.float64)[:, None]
_I = np.arange(8, dtype=np.float64)[None, :]
_M = np.cos(np.pi * (2 * _I + 1) * _K / 16.0)
_M[0] *= np.sqrt(1.0 / 8.0)
_M[1:] *= np.sqrt(2.0 / 8.0)
_M = _M.astype(np.float32)
_MT = np.ascontiguousarray(_M.T)

# Mild frequency weights: keep DC tight, gently coarsen high AC so residual
# zeros concentrate and rANS compresses harder without JPEG-table overkill.
_FY = np.arange(8, dtype=np.float32)
_FX, _FY = np.meshgrid(_FY, _FY)
_FREQ_W = (1.0 + 0.08 * (_FX + _FY)).astype(np.float32)
_CHROMA_Q = 1.2


def _as_frames(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    arr = np.asarray(frames)
    if arr.ndim == 4:
        return [np.asarray(arr[i], dtype=np.uint8) for i in range(arr.shape[0])]
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return [np.asarray(arr, dtype=np.uint8)]
    raise ValueError(f"expected NxHxWx3 frames, got {arr.shape}")


def _pad8(frame: np.ndarray) -> Tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    if ph == 0 and pw == 0:
        return frame, h, w
    out = np.pad(frame, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return out, h, w


def _pad8_plane(ch: np.ndarray) -> Tuple[np.ndarray, int, int]:
    h, w = ch.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    if ph == 0 and pw == 0:
        return ch, h, w
    return np.pad(ch, ((0, ph), (0, pw)), mode="edge"), h, w


def _blocks(ch: np.ndarray) -> np.ndarray:
    h, w = ch.shape
    return (
        ch.reshape(h // 8, 8, w // 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 8, 8)
    )


def _unblocks(blocks: np.ndarray, h: int, w: int) -> np.ndarray:
    nby, nbx = h // 8, w // 8
    return (
        blocks.reshape(nby, nbx, 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(h, w)
    )


def _dct_plane(ch: np.ndarray) -> np.ndarray:
    b = _blocks(ch.astype(np.float32))
    return _unblocks(_M @ b @ _MT, ch.shape[0], ch.shape[1])


def _idct_plane(coef: np.ndarray) -> np.ndarray:
    b = _blocks(coef.astype(np.float32))
    return _unblocks(_MT @ b @ _M, coef.shape[0], coef.shape[1])


def _dct_image(img: np.ndarray) -> np.ndarray:
    out = np.empty_like(img, dtype=np.float32)
    for c in range(3):
        out[:, :, c] = _dct_plane(img[:, :, c])
    return out


def _idct_image(coef: np.ndarray) -> np.ndarray:
    out = np.empty_like(coef, dtype=np.float32)
    for c in range(3):
        out[:, :, c] = _idct_plane(coef[:, :, c])
    return out


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, dtype=np.float32)
    r, g, b = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=2)


def _ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y = ycbcr[:, :, 0]
    cb = ycbcr[:, :, 1] - 128.0
    cr = ycbcr[:, :, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=2)


def _downsample2(ch: np.ndarray) -> np.ndarray:
    h, w = ch.shape
    h2, w2 = h - (h % 2), w - (w % 2)
    return ch[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean(axis=(1, 3)).astype(np.float32)


def _upsample2(ch: np.ndarray, h: int, w: int) -> np.ndarray:
    up = np.repeat(np.repeat(ch, 2, axis=0), 2, axis=1)
    if up.shape[0] < h or up.shape[1] < w:
        up = np.pad(up, ((0, max(0, h - up.shape[0])), (0, max(0, w - up.shape[1]))), mode="edge")
    return up[:h, :w].astype(np.float32)


def _quant_plane(h: int, w: int, qstep: float, scale: float = 1.0) -> np.ndarray:
    nby, nbx = h // 8, w // 8
    return np.tile(_FREQ_W * float(qstep) * float(scale), (nby, nbx)).astype(np.float32)


def _quant_volume(h: int, w: int, qstep: float) -> np.ndarray:
    """Full-res YCbCr quant volume (v2 path)."""
    luma = _quant_plane(h, w, qstep, 1.0)
    chroma = _quant_plane(h, w, qstep, _CHROMA_Q)
    return np.stack([luma, chroma, chroma], axis=2)


def _chroma_padded_shape(h: int, w: int) -> Tuple[int, int]:
    ch, cw = h // 2, w // 2
    ph = ch + ((8 - ch % 8) % 8)
    pw = cw + ((8 - cw % 8) % 8)
    return ph, pw


def _syms_per_frame_420(h: int, w: int) -> int:
    ph, pw = _chroma_padded_shape(h, w)
    return int(h * w + 2 * ph * pw)


def _n_blocks(h: int, w: int) -> int:
    return int((h // 8) * (w // 8))


def _skip_bits_per_frame(h: int, w: int) -> int:
    ph, pw = _chroma_padded_shape(h, w)
    return _n_blocks(h, w) + 2 * _n_blocks(ph, pw)


def _skip_nbytes(h: int, w: int) -> int:
    return (_skip_bits_per_frame(h, w) + 7) // 8


def _pack_bits(bits: np.ndarray) -> bytes:
    b = np.asarray(bits, dtype=np.uint8).reshape(-1)
    return np.packbits(b, bitorder="big").tobytes()


def _unpack_bits(buf: bytes, n: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    need = (int(n) + 7) // 8
    if arr.size < need:
        raise ValueError("truncated skip map")
    return np.unpackbits(arr, bitorder="big")[: int(n)].astype(np.uint8)


def _pred8(plane: np.ndarray, y: int, x: int, fill: float = 128.0) -> np.ndarray:
    """Causal spatial predictor: mean of reconstructed left column and above row."""
    left = plane[y : y + 8, x - 1] if x > 0 else None
    above = plane[y - 1, x : x + 8] if y > 0 else None
    if left is None and above is None:
        return np.full((8, 8), float(fill), dtype=np.float32)
    if left is None:
        return np.repeat(np.asarray(above, dtype=np.float32).reshape(1, 8), 8, axis=0)
    if above is None:
        return np.repeat(np.asarray(left, dtype=np.float32).reshape(8, 1), 8, axis=1)
    return (
        0.5
        * (
            np.asarray(left, dtype=np.float32).reshape(8, 1)
            + np.asarray(above, dtype=np.float32).reshape(1, 8)
        )
    ).astype(np.float32)


def _quantize_coef(coef: np.ndarray, qmap: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(coef / qmap), -127, 127).astype(np.int16)


def _clip_safe_qstep(src_planes: Sequence[Tuple[np.ndarray, float]], qstep: float) -> float:
    """Raise qstep until every quantized coefficient fits in the ±127 alphabet.

    The uint8 symbol map is `q+127`. Saturating that map is a hard invariant
    break: reconstruction error grows as the requested step shrinks.
    """
    q = float(qstep)
    if q <= 0:
        raise ValueError("qstep must be positive")
    for _ in range(16):
        peak = 0.0
        for plane, scale in src_planes:
            h, w = plane.shape
            qmap = _quant_plane(h, w, q, scale)
            raw = np.rint(_dct_plane(plane) / np.maximum(qmap, 1e-8))
            peak = max(peak, float(np.max(np.abs(raw))) if raw.size else 0.0)
        if peak <= 127.0:
            return q
        q *= max(peak / 127.0, 1.05)
    return q


def _pmf_u16(symbols: np.ndarray) -> np.ndarray:
    counts = np.bincount(symbols.reshape(-1), minlength=256).astype(np.int64)
    total = int(counts.sum())
    u = np.zeros(256, dtype=np.int64)
    if total <= 0:
        u[:] = 1
    else:
        observed = counts > 0
        u[observed] = np.maximum(1, np.rint(counts[observed] * 65535.0 / total).astype(np.int64))
    drift = int(u.sum()) - 65535
    if drift > 0:
        order = np.argsort(-u)
        for i in order:
            take = min(drift, int(u[i] - (1 if counts[i] > 0 else 0)))
            if take > 0:
                u[i] -= take
                drift -= take
            if drift == 0:
                break
    elif drift < 0:
        u[int(np.argmax(counts))] += -drift
    return u.astype(np.uint16)


def _pmf_from_u16(u: np.ndarray) -> np.ndarray:
    p = np.asarray(u, dtype=np.float64)
    s = float(p.sum())
    if s <= 0:
        return np.full(256, 1.0 / 256.0)
    return p / s


def model_confidence(*, zero_frac: float, psnr_db: Optional[float] = None) -> float:
    """Prediction lock + optional recon fidelity → [0, 1] confidence.

    Near-zero residual symbols mean the temporal predictor is locked; PSNR
    (when known) adds fidelity. Both levers rise together on correlated video.
    """
    z = float(np.clip(zero_frac, 0.0, 1.0))
    if psnr_db is None:
        return float(np.clip(0.15 + 0.85 * z, 0.0, 1.0))
    fidelity = float(np.clip(float(psnr_db) / 45.0, 0.0, 1.0))
    return float(np.clip(0.40 * z + 0.60 * fidelity, 0.0, 1.0))


def _confidence_from_symbols(symbols: np.ndarray) -> Tuple[float, float]:
    if symbols.size == 0:
        return 1.0, model_confidence(zero_frac=1.0)
    zero_frac = float(np.mean(np.asarray(symbols, dtype=np.uint8) == 127))
    return zero_frac, model_confidence(zero_frac=zero_frac)


def _encode_residual_420(
    residual: np.ndarray, qstep: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize a YCbCr residual with 4:2:0 chroma. Returns symbols, recon residual."""
    h, w = residual.shape[:2]
    qy_map = _quant_plane(h, w, qstep, 1.0)
    qy = np.clip(np.rint(_dct_plane(residual[:, :, 0]) / qy_map), -127, 127).astype(np.int16)
    y_rec = _idct_plane(qy.astype(np.float32) * qy_map)

    cb_ds = _downsample2(residual[:, :, 1])
    cr_ds = _downsample2(residual[:, :, 2])
    cb_p, ch, cw = _pad8_plane(cb_ds)
    cr_p, _, _ = _pad8_plane(cr_ds)
    qc_map = _quant_plane(cb_p.shape[0], cb_p.shape[1], qstep, _CHROMA_Q)
    qcb = np.clip(np.rint(_dct_plane(cb_p) / qc_map), -127, 127).astype(np.int16)
    qcr = np.clip(np.rint(_dct_plane(cr_p) / qc_map), -127, 127).astype(np.int16)
    cb_rec = _idct_plane(qcb.astype(np.float32) * qc_map)[:ch, :cw]
    cr_rec = _idct_plane(qcr.astype(np.float32) * qc_map)[:ch, :cw]

    symbols = np.concatenate(
        [
            (qy + 127).astype(np.uint8).ravel(),
            (qcb + 127).astype(np.uint8).ravel(),
            (qcr + 127).astype(np.uint8).ravel(),
        ]
    )
    recon = np.empty_like(residual)
    recon[:, :, 0] = y_rec
    recon[:, :, 1] = _upsample2(cb_rec, h, w)
    recon[:, :, 2] = _upsample2(cr_rec, h, w)
    return symbols, recon


def _decode_residual_420(symbols: np.ndarray, h: int, w: int, qstep: float) -> np.ndarray:
    ph, pw = _chroma_padded_shape(h, w)
    n_y = h * w
    n_c = ph * pw
    expected = n_y + 2 * n_c
    if int(symbols.size) != expected:
        raise ValueError(f"bad 420 symbol count {symbols.size} != {expected}")
    qy = symbols[:n_y].reshape(h, w).astype(np.int16) - 127
    qcb = symbols[n_y : n_y + n_c].reshape(ph, pw).astype(np.int16) - 127
    qcr = symbols[n_y + n_c :].reshape(ph, pw).astype(np.int16) - 127
    qy_map = _quant_plane(h, w, qstep, 1.0)
    qc_map = _quant_plane(ph, pw, qstep, _CHROMA_Q)
    ch, cw = h // 2, w // 2
    y_rec = _idct_plane(qy.astype(np.float32) * qy_map)
    cb_rec = _idct_plane(qcb.astype(np.float32) * qc_map)[:ch, :cw]
    cr_rec = _idct_plane(qcr.astype(np.float32) * qc_map)[:ch, :cw]
    recon = np.empty((h, w, 3), dtype=np.float32)
    recon[:, :, 0] = y_rec
    recon[:, :, 1] = _upsample2(cb_rec, h, w)
    recon[:, :, 2] = _upsample2(cr_rec, h, w)
    return recon


def _emit_or_skip_plane(
    qplane: np.ndarray,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    h, w = qplane.shape
    skips: List[int] = []
    chunks: List[np.ndarray] = []
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            qb = qplane[y : y + 8, x : x + 8]
            if np.all(qb == 0):
                skips.append(1)
            else:
                skips.append(0)
                chunks.append((qb + 127).astype(np.uint8).ravel())
    return np.asarray(skips, dtype=np.uint8), chunks


def _encode_plane_temporal_skip(
    resid: np.ndarray, qstep: float, scale: float
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    h, w = resid.shape
    qmap = _quant_plane(h, w, qstep, scale)
    q = _quantize_coef(_dct_plane(resid), qmap)
    skips, chunks = _emit_or_skip_plane(q)
    recon = _idct_plane(q.astype(np.float32) * qmap)
    return recon, skips, chunks, q


def _encode_plane_intra_skip(
    src: np.ndarray, qstep: float, scale: float
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray, float]:
    h, w = src.shape
    qmap = _quant_plane(h, w, qstep, scale)
    recon = np.full((h, w), 128.0, dtype=np.float32)
    qplane = np.zeros((h, w), dtype=np.int16)
    skips: List[int] = []
    chunks: List[np.ndarray] = []
    peak = 0.0
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            pred = _pred8(recon, y, x)
            coef = _M @ (src[y : y + 8, x : x + 8] - pred) @ _MT
            raw = np.rint(coef / qmap[y : y + 8, x : x + 8])
            peak = max(peak, float(np.max(np.abs(raw))) if raw.size else 0.0)
            qb = np.clip(raw, -127, 127).astype(np.int16)
            qplane[y : y + 8, x : x + 8] = qb
            if np.all(qb == 0):
                skips.append(1)
                recon[y : y + 8, x : x + 8] = pred
            else:
                skips.append(0)
                chunks.append((qb + 127).astype(np.uint8).ravel())
                rec = pred + (_MT @ (qb.astype(np.float32) * qmap[y : y + 8, x : x + 8]) @ _M)
                recon[y : y + 8, x : x + 8] = rec
    return recon, np.asarray(skips, dtype=np.uint8), chunks, qplane, peak


def _decode_plane_intra_skip(
    skips: np.ndarray,
    symbols: np.ndarray,
    offset: int,
    h: int,
    w: int,
    qstep: float,
    scale: float,
) -> Tuple[np.ndarray, int]:
    qmap = _quant_plane(h, w, qstep, scale)
    recon = np.full((h, w), 128.0, dtype=np.float32)
    bi = 0
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            pred = _pred8(recon, y, x)
            if int(skips[bi]):
                recon[y : y + 8, x : x + 8] = pred
            else:
                block = symbols[offset : offset + 64]
                if block.size != 64:
                    raise ValueError("truncated intra symbols")
                qb = block.reshape(8, 8).astype(np.int16) - 127
                rec = pred + (_MT @ (qb.astype(np.float32) * qmap[y : y + 8, x : x + 8]) @ _M)
                recon[y : y + 8, x : x + 8] = rec
                offset += 64
            bi += 1
    return recon, offset


def _decode_plane_temporal_skip(
    skips: np.ndarray,
    symbols: np.ndarray,
    offset: int,
    h: int,
    w: int,
    qstep: float,
    scale: float,
) -> Tuple[np.ndarray, int]:
    qmap = _quant_plane(h, w, qstep, scale)
    recon = np.zeros((h, w), dtype=np.float32)
    bi = 0
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            if not int(skips[bi]):
                block = symbols[offset : offset + 64]
                if block.size != 64:
                    raise ValueError("truncated residual symbols")
                qb = block.reshape(8, 8).astype(np.int16) - 127
                recon[y : y + 8, x : x + 8] = _MT @ (
                    qb.astype(np.float32) * qmap[y : y + 8, x : x + 8]
                ) @ _M
                offset += 64
            bi += 1
    return recon, offset


def _concat_chunks(chunks: Sequence[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.uint8)
    return np.concatenate(list(chunks)).astype(np.uint8)


def _zero_frac_from_qplanes(planes: Sequence[np.ndarray]) -> float:
    total = 0
    zeros = 0
    for q in planes:
        total += int(q.size)
        zeros += int(np.sum(q == 0))
    if total <= 0:
        return 1.0
    return float(zeros / total)


def _encode_intra_420_v4(
    ycbcr: np.ndarray, qstep: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    h, w = ycbcr.shape[:2]
    cb_ds = _downsample2(ycbcr[:, :, 1])
    cr_ds = _downsample2(ycbcr[:, :, 2])
    cb_p, ch, cw = _pad8_plane(cb_ds)
    cr_p, _, _ = _pad8_plane(cr_ds)
    q_use = float(qstep)
    for _ in range(8):
        y_rec, y_skip, y_chunks, qy, peak_y = _encode_plane_intra_skip(ycbcr[:, :, 0], q_use, 1.0)
        cb_rec, cb_skip, cb_chunks, qcb, peak_cb = _encode_plane_intra_skip(cb_p, q_use, _CHROMA_Q)
        cr_rec, cr_skip, cr_chunks, qcr, peak_cr = _encode_plane_intra_skip(cr_p, q_use, _CHROMA_Q)
        peak = max(peak_y, peak_cb, peak_cr)
        if peak <= 127.0:
            break
        q_use *= max(peak / 127.0, 1.05)
    recon = np.empty_like(ycbcr)
    recon[:, :, 0] = y_rec
    recon[:, :, 1] = _upsample2(cb_rec[:ch, :cw], h, w)
    recon[:, :, 2] = _upsample2(cr_rec[:ch, :cw], h, w)
    skips = np.concatenate([y_skip, cb_skip, cr_skip])
    symbols = _concat_chunks(y_chunks + cb_chunks + cr_chunks)
    skip_frac = float(np.mean(skips)) if skips.size else 0.0
    return symbols, recon, skips, q_use, _zero_frac_from_qplanes((qy, qcb, qcr)), skip_frac


def _encode_residual_420_v4(
    residual: np.ndarray, qstep: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    h, w = residual.shape[:2]
    cb_ds = _downsample2(residual[:, :, 1])
    cr_ds = _downsample2(residual[:, :, 2])
    cb_p, ch, cw = _pad8_plane(cb_ds)
    cr_p, _, _ = _pad8_plane(cr_ds)
    q_use = _clip_safe_qstep(
        ((residual[:, :, 0], 1.0), (cb_p, _CHROMA_Q), (cr_p, _CHROMA_Q)),
        qstep,
    )
    y_rec, y_skip, y_chunks, qy = _encode_plane_temporal_skip(residual[:, :, 0], q_use, 1.0)
    cb_rec, cb_skip, cb_chunks, qcb = _encode_plane_temporal_skip(cb_p, q_use, _CHROMA_Q)
    cr_rec, cr_skip, cr_chunks, qcr = _encode_plane_temporal_skip(cr_p, q_use, _CHROMA_Q)
    recon = np.empty_like(residual)
    recon[:, :, 0] = y_rec
    recon[:, :, 1] = _upsample2(cb_rec[:ch, :cw], h, w)
    recon[:, :, 2] = _upsample2(cr_rec[:ch, :cw], h, w)
    skips = np.concatenate([y_skip, cb_skip, cr_skip])
    symbols = _concat_chunks(y_chunks + cb_chunks + cr_chunks)
    skip_frac = float(np.mean(skips)) if skips.size else 0.0
    return symbols, recon, skips, q_use, _zero_frac_from_qplanes((qy, qcb, qcr)), skip_frac


def _decode_intra_420_v4(
    symbols: np.ndarray, skips: np.ndarray, h: int, w: int, qstep: float
) -> np.ndarray:
    ph, pw = _chroma_padded_shape(h, w)
    n_y = _n_blocks(h, w)
    n_c = _n_blocks(ph, pw)
    if int(skips.size) != n_y + 2 * n_c:
        raise ValueError("bad intra skip map length")
    y_rec, off = _decode_plane_intra_skip(skips[:n_y], symbols, 0, h, w, qstep, 1.0)
    cb_rec, off = _decode_plane_intra_skip(
        skips[n_y : n_y + n_c], symbols, off, ph, pw, qstep, _CHROMA_Q
    )
    cr_rec, off = _decode_plane_intra_skip(
        skips[n_y + n_c :], symbols, off, ph, pw, qstep, _CHROMA_Q
    )
    if off != int(symbols.size):
        raise ValueError("unused intra symbols remain")
    ch, cw = h // 2, w // 2
    recon = np.empty((h, w, 3), dtype=np.float32)
    recon[:, :, 0] = y_rec
    recon[:, :, 1] = _upsample2(cb_rec[:ch, :cw], h, w)
    recon[:, :, 2] = _upsample2(cr_rec[:ch, :cw], h, w)
    return recon


def _decode_residual_420_v4(
    symbols: np.ndarray, skips: np.ndarray, h: int, w: int, qstep: float
) -> np.ndarray:
    ph, pw = _chroma_padded_shape(h, w)
    n_y = _n_blocks(h, w)
    n_c = _n_blocks(ph, pw)
    if int(skips.size) != n_y + 2 * n_c:
        raise ValueError("bad residual skip map length")
    y_rec, off = _decode_plane_temporal_skip(skips[:n_y], symbols, 0, h, w, qstep, 1.0)
    cb_rec, off = _decode_plane_temporal_skip(
        skips[n_y : n_y + n_c], symbols, off, ph, pw, qstep, _CHROMA_Q
    )
    cr_rec, off = _decode_plane_temporal_skip(
        skips[n_y + n_c :], symbols, off, ph, pw, qstep, _CHROMA_Q
    )
    if off != int(symbols.size):
        raise ValueError("unused residual symbols remain")
    ch, cw = h // 2, w // 2
    recon = np.empty((h, w, 3), dtype=np.float32)
    recon[:, :, 0] = y_rec
    recon[:, :, 1] = _upsample2(cb_rec[:ch, :cw], h, w)
    recon[:, :, 2] = _upsample2(cr_rec[:ch, :cw], h, w)
    return recon


def _pack_v4_payload(
    *,
    qstep: float,
    n: int,
    h: int,
    w: int,
    flags: int,
    skip_maps: Sequence[np.ndarray],
    symbols: np.ndarray,
) -> bytes:
    skip_blob = b"".join(_pack_bits(m) for m in skip_maps)
    expected = int(n) * _skip_nbytes(h, w)
    if len(skip_blob) != expected:
        raise RuntimeError(f"skip blob {len(skip_blob)} != {expected}")
    u16 = _pmf_u16(symbols)
    coded = rans_encode(symbols, _pmf_from_u16(u16)) if symbols.size else b""
    head = _HEAD.pack(MAGIC, VERSION, int(flags), float(qstep), int(n), int(h), int(w))
    return head + skip_blob + _NSYM.pack(int(symbols.size)) + u16.tobytes() + coded


def _unpack_v4(payload: bytes) -> Tuple[float, int, int, int, int, List[np.ndarray], np.ndarray]:
    if len(payload) < _HEAD.size:
        raise ValueError("truncated LDCT payload")
    magic, ver, flags, qstep, n, h, w = _HEAD.unpack_from(payload, 0)
    if magic != MAGIC or int(ver) != VERSION:
        raise ValueError("not a v4 LDCT payload")
    n, h, w = int(n), int(h), int(w)
    off = _HEAD.size
    skip_n = n * _skip_nbytes(h, w)
    if len(payload) < off + skip_n + _NSYM.size + 512:
        raise ValueError("truncated v4 LDCT payload")
    maps = []
    bits = _skip_bits_per_frame(h, w)
    nb = _skip_nbytes(h, w)
    for i in range(n):
        maps.append(_unpack_bits(payload[off + i * nb : off + (i + 1) * nb], bits))
    off += skip_n
    n_sym = int(_NSYM.unpack_from(payload, off)[0])
    off += _NSYM.size
    u16 = np.frombuffer(payload[off : off + 512], dtype="<u2").copy()
    off += 512
    symbols = (
        rans_decode(payload[off:], n_sym, _pmf_from_u16(u16))
        if n_sym
        else np.zeros(0, dtype=np.uint8)
    )
    return float(qstep), int(flags), n, h, w, maps, symbols


def _stats_common(
    *,
    payload: bytes,
    n_frames: int,
    orig_h: int,
    orig_w: int,
    qstep: float,
    symbols: np.ndarray,
    keyframe: Optional[bool] = None,
    zero_frac: Optional[float] = None,
    skip_frac: Optional[float] = None,
    qstep_used: Optional[float] = None,
) -> dict:
    pixels = orig_h * orig_w
    total_bits = len(payload) * 8
    raw_bytes = int(n_frames * orig_h * orig_w * 3)
    if zero_frac is None:
        zero_frac, conf = _confidence_from_symbols(symbols)
    else:
        conf = model_confidence(zero_frac=float(zero_frac))
    out = {
        "bpp": float(total_bits / max(n_frames * pixels, 1)),
        "bits_per_frame": float(total_bits / max(n_frames, 1)),
        "total_bits": float(total_bits),
        "payload_bytes": len(payload),
        "bytes_in": raw_bytes if keyframe is None else int(orig_h * orig_w * 3),
        "bytes_out": len(payload),
        "compression_ratio": float(raw_bytes if keyframe is None else orig_h * orig_w * 3)
        / float(max(len(payload), 1)),
        "n_frames": n_frames,
        "qstep": qstep if qstep_used is None else float(qstep_used),
        "qstep_requested": qstep,
        "zero_frac": float(zero_frac),
        "confidence": conf,
        "rate_source": "rans_bits",
        "codec_path": "temporal_dct_rans_v4",
        "color_space": "ycbcr",
        "chroma": "4:2:0",
        "freq_weighted": True,
        "spatial_intra": True,
        "skip_blocks": True,
    }
    if skip_frac is not None:
        out["skip_frac"] = float(skip_frac)
    if keyframe is not None:
        out["keyframe"] = keyframe
        out["bytes_in"] = int(orig_h * orig_w * 3)
        out["compression_ratio"] = float(out["bytes_in"]) / float(max(len(payload), 1))
    return out


def encode_temporal_dct(
    frames: Sequence[np.ndarray],
    *,
    qstep: float = 16.0,
) -> Tuple[bytes, List[np.ndarray], dict]:
    """Encode RGB frames. Returns payload, reconstructions, rate stats."""
    flist = _as_frames(frames)
    if not flist:
        raise ValueError("encode_temporal_dct: empty frame list")
    qstep = float(qstep)
    if qstep <= 0:
        raise ValueError("qstep must be positive")

    orig_h, orig_w = flist[0].shape[:2]
    padded = [_pad8(np.asarray(f, dtype=np.uint8))[0] for f in flist]
    H, W = padded[0].shape[:2]

    prev = None
    recons_full: List[np.ndarray] = []
    sym_chunks: List[np.ndarray] = []
    skip_maps: List[np.ndarray] = []
    zero_acc = 0.0
    skip_acc = 0.0
    q_used = qstep
    for i, frame in enumerate(padded):
        x = _rgb_to_ycbcr(frame)
        if prev is None:
            symbols, recon_yc, skips, q_frame, zf, sf = _encode_intra_420_v4(x, qstep)
        else:
            symbols, resid_rec, skips, q_frame, zf, sf = _encode_residual_420_v4(x - prev, qstep)
            recon_yc = prev + resid_rec
        q_used = max(q_used, float(q_frame))
        prev = recon_yc
        recons_full.append(np.clip(_ycbcr_to_rgb(recon_yc), 0, 255))
        sym_chunks.append(symbols)
        skip_maps.append(skips)
        zero_acc += float(zf)
        skip_acc += float(sf)

    symbols = _concat_chunks(sym_chunks)
    payload = _pack_v4_payload(
        qstep=q_used,
        n=len(flist),
        h=H,
        w=W,
        flags=_FLAG_INTRA,
        skip_maps=skip_maps,
        symbols=symbols,
    )
    recons = [r[:orig_h, :orig_w].astype(np.uint8) for r in recons_full]
    stats = _stats_common(
        payload=payload,
        n_frames=len(flist),
        orig_h=orig_h,
        orig_w=orig_w,
        qstep=qstep,
        symbols=symbols,
        zero_frac=zero_acc / max(len(flist), 1),
        skip_frac=skip_acc / max(len(flist), 1),
        qstep_used=q_used,
    )
    return payload, recons, stats


def encode_frame(
    frame: np.ndarray,
    prev: np.ndarray | None = None,
    *,
    qstep: float = 16.0,
) -> Tuple[bytes, np.ndarray, dict]:
    """Encode one RGB frame against the previous reconstruction.

    ``prev`` is the prior reconstruction (or None for an I-frame predicted
    from spatial neighbors). The payload is a one-frame LDCT blob; its length
    is the countable rate.
    """
    qstep = float(qstep)
    if qstep <= 0:
        raise ValueError("qstep must be positive")
    src = np.asarray(frame, dtype=np.uint8)
    padded, orig_h, orig_w = _pad8(src)
    H, W = padded.shape[:2]
    x = _rgb_to_ycbcr(padded)
    if prev is None:
        symbols, recon_yc, skips, q_use, zf, sf = _encode_intra_420_v4(x, qstep)
        flags = _FLAG_INTRA
        keyframe = True
    else:
        prev_p, _, _ = _pad8(np.asarray(prev, dtype=np.uint8))
        if prev_p.shape != padded.shape:
            symbols, recon_yc, skips, q_use, zf, sf = _encode_intra_420_v4(x, qstep)
            flags = _FLAG_INTRA
            keyframe = True
        else:
            pred = _rgb_to_ycbcr(prev_p)
            symbols, resid_rec, skips, q_use, zf, sf = _encode_residual_420_v4(x - pred, qstep)
            recon_yc = pred + resid_rec
            flags = 0
            keyframe = False
    payload = _pack_v4_payload(
        qstep=q_use,
        n=1,
        h=H,
        w=W,
        flags=flags,
        skip_maps=[skips],
        symbols=symbols,
    )
    recon = np.clip(_ycbcr_to_rgb(recon_yc), 0, 255)[:orig_h, :orig_w].astype(np.uint8)
    stats = _stats_common(
        payload=payload,
        n_frames=1,
        orig_h=orig_h,
        orig_w=orig_w,
        qstep=qstep,
        symbols=symbols,
        keyframe=keyframe,
        zero_frac=zf,
        skip_frac=sf,
        qstep_used=q_use,
    )
    return payload, recon, stats


def _pred_ycbcr(prev: np.ndarray | None, h: int, w: int) -> np.ndarray:
    if prev is None:
        return np.full((h, w, 3), 128.0, dtype=np.float32)
    prev_p, _, _ = _pad8(np.asarray(prev, dtype=np.uint8))
    if prev_p.shape != (h, w, 3):
        return np.full((h, w, 3), 128.0, dtype=np.float32)
    return _rgb_to_ycbcr(prev_p)


def _decode_v4_frames(
    symbols: np.ndarray,
    maps: Sequence[np.ndarray],
    n: int,
    h: int,
    w: int,
    qstep: float,
    flags: int,
) -> List[np.ndarray]:
    prev = None
    recons: List[np.ndarray] = []
    offset = 0
    for i in range(n):
        skips = maps[i]
        n_coded = int(np.sum(skips == 0)) * 64
        chunk = symbols[offset : offset + n_coded]
        if chunk.size != n_coded:
            raise ValueError("v4 symbol stream shorter than skip map")
        offset += n_coded
        intra = prev is None or (i == 0 and (int(flags) & _FLAG_INTRA))
        if intra:
            recon_yc = _decode_intra_420_v4(chunk, skips, h, w, qstep)
        else:
            recon_yc = prev + _decode_residual_420_v4(chunk, skips, h, w, qstep)
        prev = recon_yc
        recons.append(np.clip(_ycbcr_to_rgb(recon_yc), 0, 255).astype(np.uint8))
    if offset != int(symbols.size):
        raise ValueError("v4 symbol stream longer than skip map")
    return recons


def _decode_v3_frames(symbols: np.ndarray, n: int, h: int, w: int, qstep: float) -> List[np.ndarray]:
    per = _syms_per_frame_420(h, w)
    if int(symbols.size) != n * per:
        raise ValueError(f"v3 symbol count {symbols.size} != {n * per}")
    prev = None
    recons: List[np.ndarray] = []
    for i in range(n):
        chunk = symbols[i * per : (i + 1) * per]
        pred = prev if prev is not None else np.full((h, w, 3), 128.0, dtype=np.float32)
        resid = _decode_residual_420(chunk, h, w, qstep)
        recon_yc = pred + resid
        prev = recon_yc
        recons.append(np.clip(_ycbcr_to_rgb(recon_yc), 0, 255).astype(np.uint8))
    return recons


def _decode_v2_frames(symbols: np.ndarray, n: int, h: int, w: int, qstep: float) -> List[np.ndarray]:
    q_frames = symbols.reshape(n, h, w, 3).astype(np.int16) - 127
    Q = _quant_volume(h, w, float(qstep))
    prev = None
    recons: List[np.ndarray] = []
    for i in range(n):
        pred = prev if prev is not None else np.full((h, w, 3), 128.0, dtype=np.float32)
        recon_yc = pred + _idct_image(q_frames[i].astype(np.float32) * Q)
        prev = recon_yc
        recons.append(np.clip(_ycbcr_to_rgb(recon_yc), 0, 255).astype(np.uint8))
    return recons


def _decode_v1_frames(symbols: np.ndarray, n: int, h: int, w: int, qstep: float) -> List[np.ndarray]:
    q_frames = symbols.reshape(n, h, w, 3).astype(np.int16) - 127
    prev = None
    recons: List[np.ndarray] = []
    for i in range(n):
        pred = prev if prev is not None else np.full((h, w, 3), 128.0, dtype=np.float32)
        recon = np.clip(pred + _idct_image(q_frames[i].astype(np.float32) * float(qstep)), 0, 255)
        prev = recon
        recons.append(recon.astype(np.uint8))
    return recons


def decode_frame(payload: bytes, prev: np.ndarray | None = None) -> np.ndarray:
    """Invert ``encode_frame``. ``prev`` must be the same prediction the encoder used."""
    if len(payload) < _HEAD.size:
        raise ValueError("truncated LDCT payload")
    magic, ver, flags, qstep, n, h, w = _HEAD.unpack_from(payload, 0)
    if magic != MAGIC or int(n) != 1:
        raise ValueError("decode_frame expects a one-frame LDCT payload")
    ver = int(ver)
    if ver == VERSION:
        qstep_u, flags_u, _n, hh, ww, maps, symbols = _unpack_v4(payload)
        intra = prev is None or (int(flags_u) & _FLAG_INTRA)
        if intra:
            recon_yc = _decode_intra_420_v4(symbols, maps[0], hh, ww, qstep_u)
        else:
            pred = _pred_ycbcr(prev, hh, ww)
            recon_yc = pred + _decode_residual_420_v4(symbols, maps[0], hh, ww, qstep_u)
        return np.clip(_ycbcr_to_rgb(recon_yc), 0, 255).astype(np.uint8)
    if len(payload) < _HEAD.size + 512:
        raise ValueError("truncated LDCT payload")
    if ver not in (VERSION_RGB_UNIFORM, VERSION_YCBCR_FULL, VERSION_CHROMA420):
        raise ValueError(f"unsupported LDCT version {ver}")
    off = _HEAD.size
    u16 = np.frombuffer(payload[off : off + 512], dtype="<u2").copy()
    if ver == VERSION_CHROMA420:
        n_sym = _syms_per_frame_420(int(h), int(w))
    else:
        n_sym = int(h) * int(w) * 3
    symbols = rans_decode(payload[off + 512 :], n_sym, _pmf_from_u16(u16))
    if ver == VERSION_CHROMA420:
        pred = _pred_ycbcr(prev, int(h), int(w))
        resid = _decode_residual_420(symbols, int(h), int(w), float(qstep))
        return np.clip(_ycbcr_to_rgb(pred + resid), 0, 255).astype(np.uint8)
    if ver == VERSION_YCBCR_FULL:
        q = symbols.reshape(int(h), int(w), 3).astype(np.int16) - 127
        Q = _quant_volume(int(h), int(w), float(qstep))
        pred = _pred_ycbcr(prev, int(h), int(w))
        return np.clip(_ycbcr_to_rgb(pred + _idct_image(q.astype(np.float32) * Q)), 0, 255).astype(
            np.uint8
        )
    q = symbols.reshape(int(h), int(w), 3).astype(np.int16) - 127
    if prev is None:
        pred = np.full((int(h), int(w), 3), 128.0, dtype=np.float32)
    else:
        prev_p, _, _ = _pad8(np.asarray(prev, dtype=np.uint8))
        pred = (
            prev_p.astype(np.float32)
            if prev_p.shape == (int(h), int(w), 3)
            else np.full((int(h), int(w), 3), 128.0, dtype=np.float32)
        )
    return np.clip(pred + _idct_image(q.astype(np.float32) * float(qstep)), 0, 255).astype(np.uint8)


def decode_temporal_dct(payload: bytes) -> List[np.ndarray]:
    """Decode a payload from ``encode_temporal_dct``."""
    if len(payload) < _HEAD.size:
        raise ValueError("truncated LDCT payload")
    magic, ver, flags, qstep, n, h, w = _HEAD.unpack_from(payload, 0)
    if magic != MAGIC:
        raise ValueError(f"bad LDCT magic {magic!r}")
    ver = int(ver)
    if ver == VERSION:
        qstep_u, flags_u, nn, hh, ww, maps, symbols = _unpack_v4(payload)
        if nn != int(n):
            raise ValueError("v4 header mismatch")
        return _decode_v4_frames(symbols, maps, nn, hh, ww, qstep_u, flags_u)
    if len(payload) < _HEAD.size + 512:
        raise ValueError("truncated LDCT payload")
    if ver not in (VERSION_RGB_UNIFORM, VERSION_YCBCR_FULL, VERSION_CHROMA420):
        raise ValueError(f"unsupported LDCT version {ver}")
    off = _HEAD.size
    u16 = np.frombuffer(payload[off : off + 512], dtype="<u2").copy()
    off += 512
    pmf = _pmf_from_u16(u16)
    if ver == VERSION_CHROMA420:
        n_sym = int(n) * _syms_per_frame_420(int(h), int(w))
    else:
        n_sym = int(n) * int(h) * int(w) * 3
    symbols = rans_decode(payload[off:], n_sym, pmf)
    if ver == VERSION_CHROMA420:
        return _decode_v3_frames(symbols, int(n), int(h), int(w), float(qstep))
    if ver == VERSION_YCBCR_FULL:
        return _decode_v2_frames(symbols, int(n), int(h), int(w), float(qstep))
    return _decode_v1_frames(symbols, int(n), int(h), int(w), float(qstep))


def sweep_temporal_dct(
    frames: Sequence[np.ndarray],
    qsteps: Iterable[float] = (2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 96),
) -> List[dict]:
    """Operating points with countable bpp and reconstruction arrays.

    Includes fine qsteps (2–3) so matched-bpp JPEG comparisons remain possible
    after the v3/v4 rate drop, plus coarse points for below-floor wins.
    """
    points = []
    for q in qsteps:
        payload, recons, stats = encode_temporal_dct(frames, qstep=float(q))
        points.append({"payload": payload, "recons": recons, **stats})
    return points
