# Hybrid multimodal codec

**Status:** active  
**Goal:** ship the original Lydlr edge target — camera, LiDAR, IMU, and audio on one countable uplink — without putting the 17.6 dB neural recon on the camera wire.

## Why hybrid

The neural compressor is the learned fusion / RD training path. Its last full eval reconstructed structured clips at about 17.6 dB PSNR. That is not a usable camera rebuild. The vision codec already reconstructs correlated camera clips above 40 dB at far lower bpp than intra JPEG. Side sensors are short vectors: a 512-byte rANS table would dominate them, so they use closed-loop temporal residuals packed as int16.

## Wire

Each tick:

1. Camera → `encode_frame` (LDCT v4) using the previous camera reconstruction  
2. LiDAR / IMU / audio → residual vs previous reconstruction, uniform quant, int16 (+ zlib if smaller)  
3. Chunks → LYMS frame  

Rate is `len(LYMS bytes)`. Quality is measured after decode: camera PSNR, LiDAR/IMU RMSE, audio SNR.

Keyframes (spatial camera intra + independent side sensors) go out every `LYDLR_KEYFRAME_INTERVAL` ticks (default 12) so a decoder can join late or recover after a dropped BEST_EFFORT frame.

## Adaptive loop

`compression_level ∈ [0.1, 0.98]` jointly sets camera `qstep` and sensor quantizers. After each tick, `adapt_level` lowers the level when measured quality is below `min_quality`, and raises it when the uplink is over budget.

## Edge default

`edge_compressor_node` uses this path unless `LYDLR_CODEC=neural`. The payload is zlib-wrapped in LYDT by the transport layer.

## Ground decode

`ground_decoder_node` subscribes to `/lydlr/ground/uplink/compressed` (or per-node transport topics when `LYDLR_DECODE_SOURCE=nodes`), unwraps LYDT, and publishes:

- `/lydlr/{id}/recon/camera`
- `/lydlr/{id}/recon/lidar`
- `/lydlr/{id}/recon/imu`
- `/lydlr/{id}/recon/audio`

## Proof

```bash
PYTHONPATH=ros2/src/lydlr_ai python scripts/prove_multimodal.py
```

Uses `scripts/fixture_multimodal_clip.npz` (correlated camera + slowly changing LiDAR/IMU/audio). The proof round-trips both the codec and the LYDT ground decoder.

## Still outside this codec

- Real-sensor collection and neural retrain  
- Live Orin hardware run  
- Beating H.264/H.265 inter coding  
