# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Hybrid multimodal codec for the original Lydlr edge goal.

Camera frames go through the vision codec (countable rANS). LiDAR, IMU, and
audio use temporal residual int16 codecs. Chunks are framed with LYMS.
A compression level in [0.1, 0.98] jointly sets camera qstep and sensor
quantizers. Quality is measured from reconstructions, not a proxy head.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from lydlr_ai.communication.modality_codec import (
    frame_multimodal_payload,
    split_multimodal_payload,
)
from lydlr_ai.model.bench_baselines import psnr
from lydlr_ai.model.sensor_codecs import (
    AUDIO_MAGIC,
    IMU_MAGIC,
    LIDAR_MAGIC,
    decode_audio,
    decode_imu,
    decode_lidar,
    encode_audio,
    encode_imu,
    encode_lidar,
    qstep_from_level,
    rmse,
    sensor_uses_delta,
    snr_db,
)
from lydlr_ai.model.temporal_dct import decode_frame, encode_frame, model_confidence


def camera_qstep_from_level(level: float) -> float:
    return qstep_from_level(level, fine=4.0, coarse=48.0)


def _as_image_u8(image: np.ndarray) -> np.ndarray:
    x = np.asarray(image)
    if x.ndim == 3 and x.shape[0] == 3 and x.shape[-1] != 3:
        x = np.transpose(x, (1, 2, 0))
    if np.issubdtype(x.dtype, np.floating):
        peak = float(np.max(x)) if x.size else 1.0
        if peak <= 1.5:
            x = x * 255.0
        x = np.clip(x, 0, 255)
    return np.asarray(x, dtype=np.uint8)


def _audio_vector(sample: Dict[str, Any]) -> Optional[np.ndarray]:
    if sample.get("audio_wave") is not None:
        return np.asarray(sample["audio_wave"], dtype=np.float32).reshape(-1)
    if sample.get("audio") is not None:
        return np.asarray(sample["audio"], dtype=np.float32).reshape(-1)
    return None


def camera_payload_is_intra(payload: bytes) -> bool:
    """True when an LDCT camera chunk is a spatial I-frame."""
    if len(payload) < 6 or payload[:4] != b"LDCT":
        return False
    return bool(payload[5] & 1)


def payload_is_keyframe(payload: bytes) -> bool:
    """True when a LYMS frame can decode with empty codec state."""
    chunks = split_multimodal_payload(payload)
    if "camera" in chunks:
        return camera_payload_is_intra(chunks["camera"])
    for name, magic in (("lidar", LIDAR_MAGIC), ("imu", IMU_MAGIC), ("audio", AUDIO_MAGIC)):
        if name in chunks:
            return not sensor_uses_delta(chunks[name], magic)
    return False


class MultimodalCodec:
    """Closed-loop hybrid encoder/decoder with previous reconstructions."""

    def __init__(self, *, compression_level: float = 0.45, keyframe_interval: int = 12):
        self.compression_level = float(compression_level)
        self.keyframe_interval = max(0, int(keyframe_interval))
        self._tick = 0
        self.prev_image: Optional[np.ndarray] = None
        self.prev_lidar: Optional[np.ndarray] = None
        self.prev_imu: Optional[np.ndarray] = None
        self.prev_audio: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._tick = 0
        self.prev_image = None
        self.prev_lidar = None
        self.prev_imu = None
        self.prev_audio = None

    def set_level(self, level: float) -> None:
        self.compression_level = float(np.clip(level, 0.1, 0.98))

    def _force_keyframe(self) -> bool:
        if self.prev_image is None and self.prev_lidar is None and self.prev_imu is None and self.prev_audio is None:
            return True
        if self.keyframe_interval <= 0:
            return False
        return (self._tick % self.keyframe_interval) == 0

    def encode(self, sample: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any], Dict[str, Any]]:
        level = self.compression_level
        chunks: Dict[str, bytes] = {}
        recon: Dict[str, Any] = {}
        bytes_in: Dict[str, int] = {}
        bytes_out: Dict[str, int] = {}
        quality: Dict[str, float] = {}
        keyframe = self._force_keyframe()
        prev_image = None if keyframe else self.prev_image
        prev_lidar = None if keyframe else self.prev_lidar
        prev_imu = None if keyframe else self.prev_imu
        prev_audio = None if keyframe else self.prev_audio

        image = sample.get("image")
        if image is not None:
            img = _as_image_u8(image)
            qstep = camera_qstep_from_level(level)
            payload, rec, stats = encode_frame(img, prev_image, qstep=qstep)
            chunks["camera"] = payload
            recon["image"] = rec
            bytes_in["camera"] = int(img.size)
            bytes_out["camera"] = len(payload)
            cam_psnr = float(psnr(img, rec))
            quality["camera"] = float(min(1.0, cam_psnr / 45.0))
            recon["camera_psnr"] = cam_psnr
            recon["camera_stats"] = stats
            self.prev_image = rec

        lidar = sample.get("lidar")
        if lidar is not None:
            qstep = qstep_from_level(level, fine=0.005, coarse=0.08)
            payload, rec = encode_lidar(lidar, prev_lidar, qstep=qstep)
            chunks["lidar"] = payload
            recon["lidar"] = rec
            raw = np.asarray(lidar, dtype=np.float32).reshape(-1)
            bytes_in["lidar"] = int(raw.size * 4)
            bytes_out["lidar"] = len(payload)
            err = rmse(raw, rec)
            quality["lidar"] = float(1.0 / (1.0 + err / 0.05))
            recon["lidar_rmse"] = err
            self.prev_lidar = rec

        imu = sample.get("imu")
        if imu is not None:
            qstep = qstep_from_level(level, fine=0.0005, coarse=0.02)
            payload, rec = encode_imu(imu, prev_imu, qstep=qstep)
            chunks["imu"] = payload
            recon["imu"] = rec
            raw = np.asarray(imu, dtype=np.float32).reshape(-1)[:6]
            bytes_in["imu"] = int(raw.size * 4)
            bytes_out["imu"] = len(payload)
            err = rmse(raw, rec)
            quality["imu"] = float(1.0 / (1.0 + err / 0.01))
            recon["imu_rmse"] = err
            self.prev_imu = rec

        audio = _audio_vector(sample)
        if audio is not None:
            qstep = qstep_from_level(level, fine=0.0005, coarse=0.01)
            payload, rec = encode_audio(audio, prev_audio, qstep=qstep)
            chunks["audio"] = payload
            recon["audio"] = rec
            bytes_in["audio"] = int(audio.size * 4)
            bytes_out["audio"] = len(payload)
            recon["audio_snr_db"] = snr_db(audio, rec)
            quality["audio"] = float(min(1.0, max(0.0, recon["audio_snr_db"] / 40.0)))
            self.prev_audio = rec

        if not chunks:
            raise ValueError("multimodal encode needs at least one modality")

        framed = frame_multimodal_payload(chunks)
        total_in = int(sum(bytes_in.values()))
        total_out = len(framed)
        q_vals = list(quality.values())
        q_score = float(np.mean(q_vals)) if q_vals else 0.0
        cam_stats = recon.get("camera_stats") or {}
        conf = model_confidence(
            zero_frac=float(cam_stats.get("zero_frac", 0.0)),
            psnr_db=recon.get("camera_psnr"),
        )
        stats = {
            "codec_path": "hybrid_multimodal_v1",
            "rate_source": "framed_bytes",
            "keyframe": keyframe,
            "compression_level": level,
            "bytes_in": total_in,
            "bytes_out": total_out,
            "compression_ratio": float(total_in) / float(max(total_out, 1)),
            "quality_score": q_score,
            "confidence": conf,
            "modality_bytes_in": bytes_in,
            "modality_bytes_out": bytes_out,
            "modality_quality": quality,
            "camera_psnr": recon.get("camera_psnr"),
            "lidar_rmse": recon.get("lidar_rmse"),
            "imu_rmse": recon.get("imu_rmse"),
            "audio_snr_db": recon.get("audio_snr_db"),
        }
        self._tick += 1
        return framed, recon, stats

    def needs_keyframe(self) -> bool:
        return (
            self.prev_image is None
            and self.prev_lidar is None
            and self.prev_imu is None
            and self.prev_audio is None
        )

    def decode(self, payload: bytes) -> Dict[str, Any]:
        if self.needs_keyframe() and not payload_is_keyframe(payload):
            raise ValueError("hybrid decoder needs a keyframe")
        chunks = split_multimodal_payload(payload)
        recon: Dict[str, Any] = {}
        if "camera" in chunks:
            rec = decode_frame(chunks["camera"], self.prev_image)
            recon["image"] = rec
            self.prev_image = rec
        if "lidar" in chunks:
            rec = decode_lidar(chunks["lidar"], self.prev_lidar)
            recon["lidar"] = rec
            self.prev_lidar = rec
        if "imu" in chunks:
            rec = decode_imu(chunks["imu"], self.prev_imu)
            recon["imu"] = rec
            self.prev_imu = rec
        if "audio" in chunks:
            rec = decode_audio(chunks["audio"], self.prev_audio)
            recon["audio"] = rec
            self.prev_audio = rec
        return recon


def adapt_level(
    *,
    level: float,
    quality_score: float,
    min_quality: float = 0.75,
    budget_ratio: float = 1.0,
) -> float:
    """Raise compression when over budget; ease it when quality is short."""
    x = float(level)
    if quality_score < float(min_quality):
        x -= 0.08
    elif budget_ratio > 1.05:
        x += 0.06
    elif budget_ratio < 0.70 and quality_score > min_quality + 0.05:
        x += 0.03
    return float(np.clip(x, 0.1, 0.98))
