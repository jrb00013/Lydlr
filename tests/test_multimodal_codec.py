"""Hybrid multimodal codec: camera + LiDAR + IMU + audio round-trip."""

from __future__ import annotations

import numpy as np

from lydlr_ai.model.multimodal_codec import MultimodalCodec, adapt_level, payload_is_keyframe
from lydlr_ai.model.sensor_codecs import (
    decode_audio,
    decode_imu,
    decode_lidar,
    encode_audio,
    encode_imu,
    encode_lidar,
)
from lydlr_ai.model.temporal_residual import synthetic_correlated_clip
from lydlr_ai.model.uplink_decode import UplinkDecoder, wrap_hybrid_lydt


def test_sensor_codecs_roundtrip_and_delta():
    lidar = np.linspace(-1, 1, 64, dtype=np.float32)
    payload, recon = encode_lidar(lidar, None, qstep=0.02)
    back = decode_lidar(payload, None)
    np.testing.assert_allclose(back, recon, atol=1e-6)
    nxt = lidar + 0.01
    payload2, recon2 = encode_lidar(nxt, recon, qstep=0.02)
    back2 = decode_lidar(payload2, recon)
    np.testing.assert_allclose(back2, recon2, atol=1e-6)
    assert len(payload2) <= len(payload) + 8

    imu = np.array([0.1, 0.2, 9.81, 0.0, 0.01, 0.0], dtype=np.float32)
    ip, ir = encode_imu(imu, None, qstep=0.001)
    np.testing.assert_allclose(decode_imu(ip, None), ir, atol=1e-6)

    wave = (0.05 * np.sin(np.linspace(0, 20, 512))).astype(np.float32)
    ap, ar = encode_audio(wave, None, qstep=0.002)
    np.testing.assert_allclose(decode_audio(ap, None), ar, atol=1e-6)
    assert len(ap) < wave.size * 4


def test_multimodal_roundtrip_matches_encoder():
    images = synthetic_correlated_clip(n=4, h=32, w=48, seed=4)
    enc = MultimodalCodec(compression_level=0.4)
    dec = MultimodalCodec(compression_level=0.4)
    rng = np.random.default_rng(0)
    lidar = rng.normal(0, 0.3, size=32).astype(np.float32)
    prev_ratio = None
    for i, image in enumerate(images):
        lidar = (0.9 * lidar + 0.02 * rng.normal(size=32)).astype(np.float32)
        sample = {
            "image": image,
            "lidar": lidar,
            "imu": np.array([0.01 * i, 0.0, 9.81, 0.0, 0.0, 0.0], dtype=np.float32),
            "audio_wave": (0.03 * np.sin(np.linspace(0, 8 + i, 256))).astype(np.float32),
        }
        payload, recon, stats = enc.encode(sample)
        back = dec.decode(payload)
        np.testing.assert_array_equal(back["image"], recon["image"])
        np.testing.assert_allclose(back["lidar"], recon["lidar"], atol=1e-6)
        np.testing.assert_allclose(back["imu"], recon["imu"], atol=1e-6)
        np.testing.assert_allclose(back["audio"], recon["audio"], atol=1e-6)
        assert stats["codec_path"] == "hybrid_multimodal_v1"
        assert stats["rate_source"] == "framed_bytes"
        assert stats["bytes_out"] == len(payload)
        assert stats["compression_ratio"] > 1.5
        assert stats["camera_psnr"] > 28.0
        prev_ratio = stats["compression_ratio"]
    assert prev_ratio is not None


def test_adapt_level_protects_quality_then_budget():
    low_q = adapt_level(level=0.6, quality_score=0.4, min_quality=0.75, budget_ratio=1.2)
    assert low_q < 0.6
    over = adapt_level(level=0.4, quality_score=0.9, min_quality=0.75, budget_ratio=1.3)
    assert over > 0.4


def _sample(image, i, lidar):
    return {
        "image": image,
        "lidar": lidar,
        "imu": np.array([0.01 * i, 0.0, 9.81, 0.0, 0.0, 0.0], dtype=np.float32),
        "audio_wave": (0.03 * np.sin(np.linspace(0, 8 + i, 256))).astype(np.float32),
    }


def test_lydt_uplink_roundtrip_and_drop_recovery():
    images = synthetic_correlated_clip(n=8, h=32, w=48, seed=5)
    enc = MultimodalCodec(compression_level=0.4, keyframe_interval=4)
    dec = UplinkDecoder(keyframe_interval=4)
    rng = np.random.default_rng(1)
    lidar = rng.normal(0, 0.3, size=32).astype(np.float32)
    recovered = 0
    skipped_after_drop = 0
    dropped_seq = 3
    waiting_for_keyframe = False
    for i, image in enumerate(images):
        lidar = (0.9 * lidar + 0.02 * rng.normal(size=32)).astype(np.float32)
        payload, recon, stats = enc.encode(_sample(image, i, lidar))
        seq = i + 1
        frame = wrap_hybrid_lydt(payload, seq=seq, bytes_in=stats["bytes_in"])
        if seq == dropped_seq:
            waiting_for_keyframe = True
            continue
        back = dec.feed_lydt(frame)
        if waiting_for_keyframe:
            if back is None:
                skipped_after_drop += 1
                assert not payload_is_keyframe(payload)
                continue
            waiting_for_keyframe = False
            assert payload_is_keyframe(payload)
        assert back is not None
        np.testing.assert_array_equal(back["image"], recon["image"])
        recovered += 1
    assert skipped_after_drop >= 1
    assert recovered >= 4
    assert stats["keyframe"] in (True, False)
