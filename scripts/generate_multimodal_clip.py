#!/usr/bin/env python3
# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Generate a temporally correlated multimodal clip: camera, LiDAR, IMU, audio."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2" / "src" / "lydlr_ai"))

from lydlr_ai.model.temporal_residual import synthetic_correlated_clip  # noqa: E402


def generate_multimodal_clip(
    *,
    n: int = 16,
    h: int = 96,
    w: int = 128,
    lidar_n: int = 64,
    audio_n: int = 1024,
    seed: int = 7,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    images = synthetic_correlated_clip(n=n, h=h, w=w, seed=seed)
    frames = []
    scan = rng.normal(0.0, 0.4, size=lidar_n).astype(np.float32)
    for i, image in enumerate(images):
        t = i / 10.0
        scan = (0.92 * scan + 0.08 * rng.normal(0.0, 0.4, size=lidar_n)).astype(np.float32)
        scan = scan + np.float32(0.03 * math.sin(t))
        wave_t = np.linspace(0, 1, audio_n, dtype=np.float32)
        wave = (
            0.04 * np.sin(2 * math.pi * (220 + 8 * math.sin(t)) * wave_t)
            + 0.004 * rng.normal(size=audio_n)
        ).astype(np.float32)
        frames.append(
            {
                "image": np.asarray(image, dtype=np.uint8),
                "lidar": scan.copy(),
                "imu": np.array(
                    [
                        0.12 * math.sin(t),
                        0.08 * math.cos(t * 0.7),
                        9.81,
                        0.01 * math.sin(t * 1.3),
                        0.01 * math.cos(t),
                        0.004,
                    ],
                    dtype=np.float32,
                ),
                "audio_wave": wave,
            }
        )
    return frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--out", type=Path, default=ROOT / "scripts" / "fixture_multimodal_clip.npz")
    args = p.parse_args()
    frames = generate_multimodal_clip(n=args.frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        frames=np.array(frames, dtype=object),
        hz=np.array(10.0),
        kind=np.array("correlated_multimodal"),
    )
    print(f"wrote {args.out} frames={len(frames)} bytes={args.out.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
