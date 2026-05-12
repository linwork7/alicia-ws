#!/usr/bin/env python3
"""
Alicia-D Hand-Eye Reprojection Checker (Version 2 - Remote Control & Publishing)

Usage:
1. Run this node.
2. Publish command to start: 
   ros2 topic pub -1 /reproj_check_command std_msgs/msg/String "{data: 'start'}"
3. Publish command to check error:
   ros2 topic pub -1 /reproj_check_command std_msgs/msg/String "{data: 'check'}"
"""

import sys
import yaml
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener, TransformException


class HandEyeReprojectionCheck(Node):

    def __init__(self):
        super().__init__('hand_eye_reprojection_check')

        # === Parameters ===
        self.declare_parameter(
            'yaml_path',
            '/home/rpp/robotic-arm/src/alicia_d_calibration/config/hand_eye_calibration_result.yaml'
        )
        self.declare_parameter('aruco_dict', 'DICT_4X4_50')
        self.declare_parameter('marker_size', 0.1)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('gripper_frame', 'gripper_center')

        yaml_path = self.get_parameter('yaml_path').value
        self.marker_size = self.get_parameter('marker_size').value
        self.base_frame = self.get_parameter('base_frame').value
        self.gripper_frame = self.get_parameter('gripper_frame').value
        self.aruco_dict_name = self.get_parameter('aruco_dict').value

        # === Load Calibration ===
        self.T_gripper2cam = self.load_calibration_yaml(yaml_path)
        if self.T_gripper2cam is None:
            sys.exit(1)

        # === ROS Interfaces ===
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._init_aruco_detector()
        # Subscribers
        self.sub_info = self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info', self.info_callback,
            1)
        self.sub_img = self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.image_callback, 1)
        self.sub_cmd = self.create_subscription(String, 'reproj_check_command',
                                                self.command_callback, 10)

        # Publisher for Visualization
        self.viz_pub = self.create_publisher(Image, '~/reprojection_viz', 10)

        # === State Variables ===
        self.camera_matrix = None
        self.dist_coeffs = None
        self.T_base2marker = None
        self.current_state = "IDLE"  # IDLE, START_PENDING, CHECKING

        # ArUco Config
        dict_mapping = {
            'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
            'DICT_5X5_100': cv2.aruco.DICT_5X5_100
        }
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(
            dict_mapping.get(self.aruco_dict_name, cv2.aruco.DICT_4X4_50))
        self.aruco_params = cv2.aruco.DetectorParameters()

        half_s = self.marker_size / 2.0
        self.marker_obj_pts = np.array(
            [[-half_s, half_s, 0], [half_s, half_s, 0], [half_s, -half_s, 0],
             [-half_s, -half_s, 0]],
            dtype=np.float32)

        self.get_logger().info(
            "Reprojection Checker V2 Online. Listening to 'reproj_check_command'..."
        )

    def load_calibration_yaml(self, path):
        try:
            with open(path, 'r') as f:
                data = yaml.safe_load(f)
                matrix = np.array(
                    data['hand_eye_calibration']['transform']['matrix_4x4'])
                return matrix
        except Exception as e:
            self.get_logger().error(f"Failed to load YAML: {e}")
            return None

    def command_callback(self, msg):
        cmd = msg.data.lower().strip()
        if cmd == "start":
            self.current_state = "START_PENDING"
            self.T_base2marker = None
            self.get_logger().info(
                "Command received: START. Waiting for marker to lock reference pose..."
            )
        elif cmd == "check":
            if self.T_base2marker is not None:
                self.current_state = "CHECKING"
                self.get_logger().info(
                    "Command received: CHECK. Reprojection analysis active.")
            else:
                self.get_logger().warn(
                    "Cannot check: No reference pose locked. Send 'start' first."
                )
        elif cmd == "reset":
            self.current_state = "IDLE"
            self.T_base2marker = None
            self.get_logger().info("System Reset to IDLE.")

    def info_callback(self, msg):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape((3, 3))
            self.dist_coeffs = np.array(msg.d)

    def get_tf_matrix(self, target, source, msg_stamp=None):
        try:
            if msg_stamp is None:
                lookup_time = rclpy.time.Time()
            else:
                lookup_time = rclpy.time.Time.from_msg(msg_stamp)

            t = self.tf_buffer.lookup_transform(
                target,
                source,
                lookup_time,
                timeout=rclpy.duration.Duration(seconds=1.0))
            T = np.eye(4)
            T[:3, :3] = R.from_quat([
                t.transform.rotation.x, t.transform.rotation.y,
                t.transform.rotation.z, t.transform.rotation.w
            ]).as_matrix()
            T[:3, 3] = [
                t.transform.translation.x, t.transform.translation.y,
                t.transform.translation.z
            ]
            return T
        except TransformException as e:
            self.get_logger().warn(f"TF Lookup failed: {e}",
                                   throttle_duration_sec=2.0)
            return None

    def image_callback(self, msg):
        if self.camera_matrix is None:
            return

        cv_img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = self.aruco_detector.detectMarkers(gray)

        detected_corners = None
        if ids is not None and len(ids) > 0:
            detected_corners = corners[0][0]
            cv2.aruco.drawDetectedMarkers(cv_img, corners, ids)

            # --- Handle 'START' Command: Capture Reference ---
            if self.current_state == "START_PENDING":
                success, rvec, tvec = cv2.solvePnP(self.marker_obj_pts,
                                                   detected_corners,
                                                   self.camera_matrix,
                                                   self.dist_coeffs)
                T_base2gripper = self.get_tf_matrix(self.base_frame,
                                                    self.gripper_frame,
                                                    msg.header.stamp)
                if success and T_base2gripper is not None:
                    T_cam2marker = np.eye(4)
                    T_cam2marker[:3, :3], _ = cv2.Rodrigues(rvec)
                    T_cam2marker[:3, 3] = tvec.flatten()
                    # T_base_marker = T_base_gripper * T_gripper_cam * T_cam_marker
                    self.T_base2marker = T_base2gripper @ self.T_gripper2cam @ T_cam2marker
                    self.current_state = "IDLE"  # Revert to idle until 'check' is called
                    self.get_logger().info(
                        "Reference Pose and aruco detection LOCKED. Ready for 'check' command."
                    )
                self.get_logger().info(f'  T_base2gripper, {T_base2gripper}')

        # --- Handle 'CHECK' Command: Reprojection ---
        if self.current_state == "CHECKING" and self.T_base2marker is not None:
            T_base2gripper = self.get_tf_matrix(self.base_frame,
                                                self.gripper_frame, msg.header.stamp)
            if T_base2gripper is not None:
                T_base2cam = T_base2gripper @ self.T_gripper2cam
                T_cam2marker_proj = np.linalg.inv(
                    T_base2cam) @ self.T_base2marker
                self.get_logger().info(f'  T_base2gripper, {T_base2gripper}')

                self.get_logger().info(f'  T_base2marker, {self.T_base2marker}')

                rvec_proj, _ = cv2.Rodrigues(T_cam2marker_proj[:3, :3])
                tvec_proj = T_cam2marker_proj[:3, 3]

                proj_pts, _ = cv2.projectPoints(self.marker_obj_pts, rvec_proj,
                                                tvec_proj, self.camera_matrix,
                                                self.dist_coeffs)
                proj_pts = proj_pts.reshape(-1, 2)

                # Draw Projection (Red)
                pts_int = np.int32(proj_pts)
                cv2.polylines(cv_img, [pts_int], True, (0, 0, 255), 2)
                for p in pts_int:
                    cv2.circle(cv_img, tuple(p), 4, (0, 0, 255), -1)

                if detected_corners is not None:
                    error = np.mean(
                        np.linalg.norm(detected_corners - proj_pts, axis=1))
                    cv2.putText(cv_img, f"ERROR: {error:.2f} px", (30, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # Overlay Status info
        cv2.putText(cv_img, f"STATE: {self.current_state}", (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Publish to ROS
        self.viz_pub.publish(self.bridge.cv2_to_imgmsg(cv_img, "bgr8"))

    def _init_aruco_detector(self):
        """初始化 ArUco 检测器"""
        # ArUco 字典映射
        aruco_dict_map = {
            'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
            'DICT_4X4_100': cv2.aruco.DICT_4X4_100,
            'DICT_4X4_250': cv2.aruco.DICT_4X4_250,
            'DICT_4X4_1000': cv2.aruco.DICT_4X4_1000,
            'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
            'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
            'DICT_5X5_250': cv2.aruco.DICT_5X5_250,
            'DICT_5X5_1000': cv2.aruco.DICT_5X5_1000,
            'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
            'DICT_6X6_100': cv2.aruco.DICT_6X6_100,
            'DICT_6X6_250': cv2.aruco.DICT_6X6_250,
            'DICT_6X6_1000': cv2.aruco.DICT_6X6_1000,
            'DICT_7X7_50': cv2.aruco.DICT_7X7_50,
            'DICT_7X7_100': cv2.aruco.DICT_7X7_100,
            'DICT_7X7_250': cv2.aruco.DICT_7X7_250,
            'DICT_7X7_1000': cv2.aruco.DICT_7X7_1000,
        }

        if self.aruco_dict_name not in aruco_dict_map:
            self.get_logger().warn(
                f'未知的 ArUco 字典: {self.aruco_dict_name}, 使用默认 DICT_4X4_50')
            self.aruco_dict_name = 'DICT_4X4_50'

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(
            aruco_dict_map[self.aruco_dict_name])
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict,
                                                      self.aruco_params)


def main(args=None):
    rclpy.init(args=args)
    node = HandEyeReprojectionCheck()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
