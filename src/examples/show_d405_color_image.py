#!/usr/bin/env python3
"""
ROS2 图像显示测试（D405 彩色图像）

目的：确认 cv2.imshow 窗口是否能刷新、以及彩色图像话题是否在发布并能被接收。

运行：
  source /opt/ros/humble/setup.bash
  source ~/alicia_ws/install/setup.bash
  python3 ./src/examples/show_d405_color_image.py --image_topic /camera/camera/color/image_raw

  （可选）如果你还没启动相机，让脚本自动启动 realsense2_camera：
  python3 ./src/examples/show_d405_color_image.py --start_rs --rs_camera_name camera

按键：
  q 退出
"""

import argparse
import os
import subprocess
import sys
import time

import cv2
from cv_bridge import CvBridge

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image


class ShowImageTest(Node):
    def __init__(
        self,
        image_topic: str,
        show: bool = True,
        save_interval_sec: float = 2.0,
        save_dir: str = ".",
    ):
        super().__init__("show_d405_color_image_test")

        self.image_topic = image_topic
        self.show = show
        self.bridge = CvBridge()
        self._imshow_disabled = False
        self.save_interval_sec = float(save_interval_sec)
        self.save_dir = save_dir
        self._last_snapshot_time = 0.0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._frame_count = 0
        self._last_log = time.time()

        self.sub = self.create_subscription(
            Image, self.image_topic, self._cb, qos
        )

        self.get_logger().info(f"Subscribing: {self.image_topic}")
        self.get_logger().info(f"show_image: {self.show}")

    def _cb(self, msg: Image) -> None:
        self._frame_count += 1
        if time.time() - self._last_log >= 2.0:
            self._last_log = time.time()
            self.get_logger().info(f"[debug] frames received: {self._frame_count}")

        # show=False 且没有发生 headless fallback 时，直接返回（避免无意义的 cv2.imwrite）
        if (not self.show) and (not self._imshow_disabled):
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge convert failed: {e}")
            return

        # 直接显示（如果 GUI 可用）
        if self.show and (not self._imshow_disabled):
            try:
                cv2.imshow("D405 Color Image Test", frame)
                # 让 GUI 事件循环运行（极关键）
                cv2.waitKey(1)
            except cv2.error as e:
                # headless OpenCV 常见报错：The function is not implemented
                self._imshow_disabled = True
                self.get_logger().warn(
                    f"cv2.imshow failed (headless OpenCV). err={e}. Will save snapshots instead."
                )

        # headless 情况：每隔 save_interval_sec 保存一张快照，给你“看到画面”的替代方案
        if self._imshow_disabled and self.show:
            now = time.time()
            if (now - self._last_snapshot_time) >= self.save_interval_sec:
                self._last_snapshot_time = now
                os.makedirs(self.save_dir, exist_ok=True)
                out_path = os.path.abspath(
                    os.path.join(
                        self.save_dir,
                        f"d405_color_snapshot_{int(now)}.jpg",
                    )
                )
                try:
                    cv2.imwrite(out_path, frame)
                except Exception:
                    pass

    def destroy_node(self):
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        super().destroy_node()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="D405 彩色图像显示测试")
    parser.add_argument(
        "--image_topic",
        type=str,
        default="/camera/camera/color/image_raw",
        help="彩色图像话题名",
    )
    parser.add_argument(
        "--no_show",
        action="store_true",
        help="只统计帧数，不显示窗口",
    )
    parser.add_argument(
        "--save_interval_sec",
        type=float,
        default=2.0,
        help="headless 模式下，每隔多少秒保存一张快照（仅当 show_image=true 时）",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=".",
        help="headless 快照保存目录",
    )
    parser.add_argument(
        "--start_rs",
        action="store_true",
        help="如果当前还没启动相机，尝试自动启动 realsense2_camera",
    )
    parser.add_argument(
        "--rs_camera_name",
        type=str,
        default="camera",
        help="realsense2_camera 的 camera 参数（默认 camera）",
    )
    # 允许兼容 ROS 的 --ros-args 这类参数
    return parser.parse_known_args(argv)[0]


def main(argv=None):
    args = parse_args(argv)

    rs_proc = None
    if getattr(args, "start_rs", False):
        cmd = [
            "ros2",
            "launch",
            "realsense2_camera",
            "rs_launch.py",
            f"camera:={args.rs_camera_name}",
        ]
        print(f"[INFO] starting realsense2_camera: {' '.join(cmd)}")
        rs_proc = subprocess.Popen(cmd)
        time.sleep(3.0)  # 给驱动进程留出启动时间

    rclpy.init(args=None)
    node = None
    try:
        node = ShowImageTest(
            image_topic=args.image_topic,
            show=(not args.no_show),
            save_interval_sec=args.save_interval_sec,
            save_dir=args.save_dir,
        )
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if rs_proc is not None:
            try:
                rs_proc.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())

