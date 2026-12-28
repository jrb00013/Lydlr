# This file is part of the Lydlr project.
#
# Copyright (C) 2025 Joseph Ronald Black
#
"""Ground decoder: reconstruct camera, LiDAR, IMU, and audio from the hybrid uplink."""

from __future__ import annotations

import os

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, UInt8MultiArray

from lydlr_ai.communication.qos import qos_compressed_egress, qos_sensor_ingress
from lydlr_ai.communication.topics import LydlrTopics, fleet_node_ids
from lydlr_ai.model.uplink_decode import UplinkDecoder


def _image_msg(rgb: np.ndarray) -> Image:
    arr = np.asarray(rgb, dtype=np.uint8)
    msg = Image()
    msg.height = int(arr.shape[0])
    msg.width = int(arr.shape[1])
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = arr.reshape(-1).tobytes()
    return msg


def _floats(vec: np.ndarray) -> Float32MultiArray:
    msg = Float32MultiArray()
    msg.data = np.asarray(vec, dtype=np.float32).reshape(-1).tolist()
    return msg


class GroundDecoderNode(Node):
    """Subscribe to ground (or per-node) LYDT frames and publish reconstructions."""

    def __init__(self):
        super().__init__("ground_decoder")
        interval = int(os.getenv("LYDLR_KEYFRAME_INTERVAL", "12"))
        self._decoder = UplinkDecoder(keyframe_interval=interval)
        self._source = os.getenv("LYDLR_DECODE_SOURCE", "ground").strip().lower()
        self._pubs = {}

        if self._source == "nodes":
            for nid in fleet_node_ids():
                self.create_subscription(
                    UInt8MultiArray,
                    LydlrTopics.compressed_transport(nid),
                    self._on_frame,
                    qos_compressed_egress(15),
                )
                self.get_logger().info(f"decoding {LydlrTopics.compressed_transport(nid)}")
        else:
            self.create_subscription(
                UInt8MultiArray,
                LydlrTopics.ground_uplink(),
                self._on_frame,
                qos_compressed_egress(20),
            )
            self.get_logger().info(f"decoding {LydlrTopics.ground_uplink()}")

    def _pub(self, node_id: str, kind: str, msg_type, topic: str):
        key = (node_id, kind)
        if key not in self._pubs:
            self._pubs[key] = self.create_publisher(msg_type, topic, qos_sensor_ingress(10))
        return self._pubs[key]

    def _on_frame(self, msg: UInt8MultiArray) -> None:
        try:
            recon = self._decoder.feed_lydt(bytes(msg.data))
        except Exception as exc:
            self.get_logger().warn(f"uplink decode failed: {exc}")
            return
        if not recon:
            return
        node_id = str(recon.get("node_id") or "node_0")
        if recon.get("image") is not None:
            topic = f"{LydlrTopics.node_base(node_id)}/recon/camera"
            self._pub(node_id, "camera", Image, topic).publish(_image_msg(recon["image"]))
        if recon.get("lidar") is not None:
            topic = f"{LydlrTopics.node_base(node_id)}/recon/lidar"
            self._pub(node_id, "lidar", Float32MultiArray, topic).publish(_floats(recon["lidar"]))
        if recon.get("imu") is not None:
            topic = f"{LydlrTopics.node_base(node_id)}/recon/imu"
            self._pub(node_id, "imu", Float32MultiArray, topic).publish(_floats(recon["imu"]))
        if recon.get("audio") is not None:
            topic = f"{LydlrTopics.node_base(node_id)}/recon/audio"
            self._pub(node_id, "audio", Float32MultiArray, topic).publish(_floats(recon["audio"]))


def main(args=None):
    rclpy.init(args=args)
    node = GroundDecoderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
