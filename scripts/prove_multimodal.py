#!/usr/bin/env python3
# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Prove the hybrid multimodal codec round-trips camera, LiDAR, IMU, and audio.

Rate is LYMS framed payload bytes. Camera reconstruction must stay in the
usable PSNR regime; side modalities must beat raw float32 size on a
correlated clip.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2" / "src" / "lydlr_ai"))

from lydlr_ai.model.bench_baselines import psnr  # noqa: E402
from lydlr_ai.model.multimodal_codec import MultimodalCodec  # noqa: E402
from lydlr_ai.model.temporal_residual import encode_jpeg_intra  # noqa: E402
from lydlr_ai.model.uplink_decode import UplinkDecoder, wrap_hybrid_lydt  # noqa: E402


def _load_frames(path: Path, n: int) -> list[dict]:
    data = np.load(path, allow_pickle=True)
    raw = data["frames"]
    frames = []
    for item in list(raw)[:n]:
        frames.append(item if isinstance(item, dict) else item.item())
    return frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fixture",
        type=Path,
        default=ROOT / "scripts" / "fixture_multimodal_clip.npz",
    )
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--level", type=float, default=0.45)
    p.add_argument("--out", type=Path, default=ROOT / "scripts" / "results" / "multimodal_proof.json")
    args = p.parse_args()

    frames = _load_frames(args.fixture, args.frames)
    enc = MultimodalCodec(compression_level=args.level)
    dec = MultimodalCodec(compression_level=args.level)
    uplink = UplinkDecoder()
    images = []
    cam_psnr = []
    lidar_rmse = []
    imu_rmse = []
    audio_snr = []
    bytes_in = 0
    bytes_out = 0
    side_in = 0
    side_out = 0
    wire_bytes = 0
    for i, sample in enumerate(frames):
        payload, recon, stats = enc.encode(sample)
        back = dec.decode(payload)
        if not np.array_equal(back["image"], recon["image"]):
            print("camera decode diverged", file=sys.stderr)
            return 1
        frame = wrap_hybrid_lydt(
            payload,
            seq=i + 1,
            bytes_in=int(stats["bytes_in"]),
            compression_ratio=float(stats["compression_ratio"]),
        )
        ground = uplink.feed_lydt(frame)
        if ground is None or not np.array_equal(ground["image"], recon["image"]):
            print("LYDT ground decode diverged", file=sys.stderr)
            return 1
        wire_bytes += len(frame)
        images.append(np.asarray(sample["image"], dtype=np.uint8))
        cam_psnr.append(float(psnr(sample["image"], recon["image"])))
        lidar_rmse.append(float(stats["lidar_rmse"]))
        imu_rmse.append(float(stats["imu_rmse"]))
        audio_snr.append(float(stats["audio_snr_db"]))
        bytes_in += int(stats["bytes_in"])
        bytes_out += int(stats["bytes_out"])
        for key in ("lidar", "imu", "audio"):
            side_in += int(stats["modality_bytes_in"].get(key, 0))
            side_out += int(stats["modality_bytes_out"].get(key, 0))

    jpeg_payloads, jpeg_recons, _ = encode_jpeg_intra(images, 40)
    jpeg_bpp = sum(8 * len(b) for b in jpeg_payloads) / (
        len(images) * images[0].shape[0] * images[0].shape[1]
    )
    jpeg_psnr = float(np.mean([psnr(a, b) for a, b in zip(images, jpeg_recons)]))
    report = {
        "success": True,
        "clip": args.fixture.name,
        "n_frames": len(frames),
        "compression_level": args.level,
        "bytes_in": bytes_in,
        "bytes_out": bytes_out,
        "lydt_bytes": wire_bytes,
        "compression_ratio": float(bytes_in) / float(max(bytes_out, 1)),
        "camera_psnr": float(np.mean(cam_psnr)),
        "lidar_rmse": float(np.mean(lidar_rmse)),
        "imu_rmse": float(np.mean(imu_rmse)),
        "audio_snr_db": float(np.mean(audio_snr)),
        "side_ratio": float(side_in) / float(max(side_out, 1)),
        "jpeg_q40_bpp": float(jpeg_bpp),
        "jpeg_q40_psnr": jpeg_psnr,
        "rate_source": "framed_bytes",
        "codec_path": "hybrid_multimodal_v1",
    }
    if report["camera_psnr"] < 30.0:
        report["success"] = False
    if report["compression_ratio"] < 2.0:
        report["success"] = False
    if report["side_ratio"] < 1.2:
        report["success"] = False
    if report["imu_rmse"] > 0.05:
        report["success"] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
