#!/usr/bin/env python3
"""
从 hand-eye 标定 YAML 自动发布静态 TF

目的：不手动抄写平移/四元数，只读取你的
  alicia_ws/src/alicia_d_calibration/config/hand_eye_calibration_result.yaml
并发布对应的 parent_frame -> child_frame 的静态变换。

用法（Linux）：
  source /opt/ros/humble/setup.bash
  source ~/alicia_ws/install/setup.bash
  python3 ./src/examples/publish_hand_eye_tf.py \
    --yaml ~/alicia_ws/src/alicia_d_calibration/config/hand_eye_calibration_result.yaml

用法（Windows + WSL 或容器内按实际路径改即可）：
  python3 ./src/examples/publish_hand_eye_tf.py --yaml /path/to/hand_eye_calibration_result.yaml
"""

import argparse
import sys
from typing import Any, Dict

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster

import yaml


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not data:
        raise RuntimeError(f"YAML 为空或无法解析: {path}")
    return data


def _extract_transform(calib_data: Dict[str, Any]) -> TransformStamped:
    # YAML 结构预计为：
    # hand_eye_calibration:
    #   frame_id:
    #   child_frame_id:
    #   transform:
    #     translation: {x,y,z}
    #     rotation: quaternion: {x,y,z,w}
    hand_eye = calib_data.get("hand_eye_calibration") or {}
    frame_id = hand_eye.get("frame_id")
    child_frame_id = hand_eye.get("child_frame_id")
    transform = hand_eye.get("transform") or {}
    translation = transform.get("translation") or {}
    rotation = (transform.get("rotation") or {}).get("quaternion") or {}

    if not frame_id or not child_frame_id:
        raise KeyError("YAML 缺少 frame_id 或 child_frame_id（hand_eye_calibration 下）")

    t = TransformStamped()
    t.header.frame_id = str(frame_id)
    t.child_frame_id = str(child_frame_id)

    # stamp 会在发送前由节点填充
    t.transform.translation.x = float(translation.get("x", 0.0))
    t.transform.translation.y = float(translation.get("y", 0.0))
    t.transform.translation.z = float(translation.get("z", 0.0))

    t.transform.rotation.x = float(rotation.get("x", 0.0))
    t.transform.rotation.y = float(rotation.get("y", 0.0))
    t.transform.rotation.z = float(rotation.get("z", 0.0))
    t.transform.rotation.w = float(rotation.get("w", 1.0))

    return t


class PublishHandEyeTF(Node):
    def __init__(self, yaml_path: str):
        super().__init__("publish_hand_eye_tf")

        self.yaml_path = yaml_path
        self.broadcaster = StaticTransformBroadcaster(self)

        calib_data = _load_yaml(self.yaml_path)
        self.t = _extract_transform(calib_data)

        self.get_logger().info(
            f"Loaded hand-eye YAML. Publishing static TF: {self.t.header.frame_id} -> {self.t.child_frame_id}"
        )

        # 让 header.stamp 每次都更新（静态广播不依赖具体时间戳，但更规范）
        self._timer = self.create_timer(1.0, self._publish_once)

    def _publish_once(self):
        self.t.header.stamp = self.get_clock().now().to_msg()
        self.broadcaster.sendTransform(self.t)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Publish static TF from hand-eye calibration YAML")
    parser.add_argument(
        "--yaml",
        type=str,
        required=True,
        help="hand_eye_calibration_result.yaml 的路径",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    rclpy.init(args=None)
    node = None
    try:
        node = PublishHandEyeTF(args.yaml)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

