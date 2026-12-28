# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Ground-side decode of LYDT hybrid multimodal uplink frames.

ROS-free so CI can round-trip the same path the decoder node uses:
LYDT → zlib → LYMS → camera v4 + LiDAR/IMU/audio residual codecs.
Dropped frames reset closed-loop state until the next keyframe.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from lydlr_ai.communication import wire
from lydlr_ai.model.multimodal_codec import MultimodalCodec, payload_is_keyframe

HYBRID_MODEL_VERSION = "hybrid_multimodal_v1"


class UplinkDecoder:
    """Per-node closed-loop decoder for hybrid LYDT compressed frames."""

    def __init__(self, *, keyframe_interval: int = 12):
        self.keyframe_interval = int(keyframe_interval)
        self._codecs: Dict[str, MultimodalCodec] = {}
        self._last_seq: Dict[str, int] = {}

    def reset(self, node_id: Optional[str] = None) -> None:
        if node_id is None:
            self._codecs.clear()
            self._last_seq.clear()
            return
        self._codecs.pop(node_id, None)
        self._last_seq.pop(node_id, None)

    def _codec(self, node_id: str) -> MultimodalCodec:
        codec = self._codecs.get(node_id)
        if codec is None:
            codec = MultimodalCodec(keyframe_interval=self.keyframe_interval)
            self._codecs[node_id] = codec
        return codec

    def feed_lydt(self, frame_bytes: bytes) -> Optional[Dict[str, Any]]:
        """Decode one LYDT compressed frame. Returns recon dict or None if skipped."""
        frame = wire.decode_compressed(frame_bytes)
        blob = wire.decompress_tensor(frame)
        if not blob.startswith(b"LYMS"):
            return None
        if frame.model_version and frame.model_version != HYBRID_MODEL_VERSION:
            if b"LDCT" not in blob and b"LLDR" not in blob:
                return None

        node_id = frame.node_id or "node_0"
        codec = self._codec(node_id)
        last = self._last_seq.get(node_id)
        if last is not None and int(frame.seq) != int(last) + 1:
            codec.reset()
        self._last_seq[node_id] = int(frame.seq)

        if codec.needs_keyframe() and not payload_is_keyframe(blob):
            return None
        try:
            recon = codec.decode(blob)
        except Exception:
            codec.reset()
            return None
        recon["node_id"] = node_id
        recon["seq"] = int(frame.seq)
        recon["bytes_out"] = int(frame.bytes_out)
        recon["model_version"] = frame.model_version
        return recon


def wrap_hybrid_lydt(
    payload: bytes,
    *,
    node_id: str = "node_0",
    seq: int = 1,
    bytes_in: int = 0,
    compression_ratio: float = 0.0,
) -> bytes:
    """Pack a LYMS hybrid payload into a LYDT compressed frame."""
    frame = wire.CompressedPayload(
        node_id=node_id,
        model_version=HYBRID_MODEL_VERSION,
        vertical="drone",
        seq=seq,
        bytes_in=bytes_in,
        bytes_out=0,
        compression_ratio=compression_ratio,
        payload=b"",
    )
    return wire.encode_compressed(frame, payload)
