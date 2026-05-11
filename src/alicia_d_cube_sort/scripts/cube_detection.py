#!/usr/bin/env python3
"""
Cube Detection Node for Alicia D Robot

This node detects colored cubes (green/blue) using HSV color space and
estimates their 3D positions using either:
1. A4 paper plane reference method (for users without depth camera)
2. Depth camera direct measurement

Features:
- Subscribes to camera image and camera info topics
- Loads and prints camera intrinsic/extrinsic parameters
- Uses CLAHE for brightness normalization
- Publishes detected cube positions as PoseArray messages; `/vision/buttons_info` JSON includes
  `lit_state` ("ON"|"OFF"|"UNKNOWN") alongside `cls` and `base_pose` when button brightness is enabled
- Supports visualization with OpenCV window
- Optional: elevator-style ring brightness on each detection (lit/unlit), color image only;
  default on; pass analyze_button_brightness:=false to disable (works with depth_mode e.g. RealSense D405).

Usage:
1. Start the robot and camera:
   ros2 launch alicia_d_moveit real_robot.launch.py gripper_type:=50mm
   ros2 launch orbbec_camera gemini_335.launch.py

2. Start cube detection:
   ros2 launch alicia_d_cube_sort cube_detection.launch.py

Author: Synria Robotics
Date: 2026-01
"""

import os
import sys
import json
from typing import Any, Dict, List, Optional
import yaml
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose
from std_msgs.msg import Header, String
from std_srvs.srv import SetBool
from cv_bridge import CvBridge
from rclpy.duration import Duration

import tf2_ros
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
import message_filters

from ament_index_python.packages import get_package_share_directory
try:
    from ultralytics import YOLO  # optional YOLO integration
    _YOLO_AVAILABLE = True
except Exception:
    _YOLO_AVAILABLE = False


class CubeDetector(Node):
    """
    Cube Detection Node
    
    Detects colored cubes using HSV color space and estimates 3D positions.
    """

    def __init__(self):
        super().__init__('cube_detector')

        # Declare parameters
        self._declare_parameters()

        # Get parameters
        self._get_parameters()

        # Initialize CV Bridge
        self.bridge = CvBridge()
        # Initialize YOLO (optional)
        # self.yolo = None
        # self._set_use_yolo(bool(getattr(self, 'use_yolo', False)), log_prefix='startup')

        self.yolo = None
        if _YOLO_AVAILABLE:
            weights_path = self.yolo_weights or os.path.join(
                os.path.expanduser('~'), 'alicia_ws', 'best.pt')
            if os.path.exists(weights_path):
                try:
                    self.get_logger().info(
                        f'Pre-loading YOLO model from {weights_path} (Main Thread)...'
                    )
                    self.yolo = YOLO(weights_path)
                    # self.yolo.to('cuda')
                    self.get_logger().info(
                        'YOLO model loaded and ready in standby.')
                except Exception as e:
                    self.get_logger().error(f'Failed to pre-load YOLO: {e}')
            else:
                self.get_logger().warn(
                    f'YOLO weights NOT FOUND at {weights_path}')

        self.use_yolo = bool(getattr(self, 'use_yolo', False))
        if self.use_yolo and self.yolo is None:
            self.use_yolo = False
            self.get_logger().warn(
                'use_yolo requested but model failed to load. Disabled.')

        # Camera intrinsics (will be set from CameraInfo)
        self.camera_matrix = None
        self.dist_coeffs = None
        self.camera_info_received = False

        # Camera extrinsics (hand-eye calibration)
        self.T_gripper_camera = None
        self.extrinsics_loaded = False

        # Depth image (for depth mode)
        self.depth_image = None
        self.depth_info_received = False

        # A4 paper plane detection
        self.a4_plane = None  # (normal, point, corners)

        # Optional per-button ring brightness (lit/unlit) temporal smoothing
        self._brightness_state: Dict[Any, Dict[str, Any]] = {}
        self._brightness_frame_idx = 0
        # self.image_cb_group = MutuallyExclusiveCallbackGroup()
        # self.depth_cb_group = MutuallyExclusiveCallbackGroup()
        # QoS profile for image topics
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                 history=HistoryPolicy.KEEP_LAST,
                                 depth=5)
        self.proc_group = MutuallyExclusiveCallbackGroup()
        self.resp_group = MutuallyExclusiveCallbackGroup()

        # Publishers for detected positions (unified topic)
        self.pub_buttons = self.create_publisher(PoseArray, '/vision/buttons',
                                                 10)
        # Optional: publish rich detection info (class, conf, pixel, box, base pose)
        self.declare_parameter('publish_button_info', True)
        self.pub_buttons_info = self.create_publisher(String,
                                                      '/vision/buttons_info',
                                                      10)
        self.pub_detection_image = self.create_publisher(
            Image, '/vision/detection_image', 10)

        self.sub_camera_info = self.create_subscription(
            CameraInfo,
            self.color_info_topic,
            self._camera_info_callback,
            10,
            callback_group=self.resp_group)

        self.srv_set_use_yolo = self.create_service(
            SetBool,
            '/vision/set_use_yolo',
            self._on_set_use_yolo,
            callback_group=self.resp_group)

        self.color_sub = message_filters.Subscriber(self,
                                                    Image,
                                                    self.color_topic,
                                                    qos_profile=qos_profile)
        self.depth_sub = message_filters.Subscriber(self,
                                                    Image,
                                                    self.depth_topic,
                                                    qos_profile=qos_profile)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub], queue_size=20, slop=2.0)
        self.ts.registerCallback(self._synchronized_callback)

        # Subscribers
        # self.sub_color_image = self.create_subscription(
        #     Image, self.color_topic, self._color_image_callback, qos_profile)

        # self.sub_camera_info = self.create_subscription(
        #     CameraInfo, self.color_info_topic, self._camera_info_callback, 10)

        # if self.depth_mode:
        #     self.sub_depth_image = self.create_subscription(
        #         Image, self.depth_topic, self._depth_image_callback, qos_profile)
        #     self.sub_depth_info = self.create_subscription(
        #         CameraInfo, self.depth_info_topic, self._depth_info_callback, 10)

        # Runtime toggle: ros2 service call /vision/set_use_yolo std_srvs/srv/SetBool "{data: true|false}"
        # self.srv_set_use_yolo = self.create_service(SetBool, '/vision/set_use_yolo', self._on_set_use_yolo)

        # Load calibration data
        self._load_calibration()

        # TF2 for coordinate transformation (camera -> base)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_ready = False
        self._imshow_warned = False

        # Headless SSH: imshow will fail or hang without a display
        if self.show_image and not os.environ.get('DISPLAY', '').strip():
            self.get_logger().warn(
                'show_image=true but DISPLAY is unset (e.g. plain SSH). Forcing show_image=false; '
                'use SSH -X, export DISPLAY=:0 on local desktop, or subscribe to /vision/detection_image.'
            )
            self.show_image = False

        # Print startup info
        self._print_startup_info()

    # def _set_use_yolo(self, enabled: bool, log_prefix: str = 'runtime') -> bool:
    #     """Enable/disable YOLO at runtime without restarting node."""
    #     enable = bool(enabled)
    #     if enable:
    #         if not _YOLO_AVAILABLE:
    #             self.get_logger().warn(f'{log_prefix}: ultralytics unavailable, keep HSV mode')
    #             self.use_yolo = False
    #             self.yolo = None
    #             return False
    #         if self.yolo is None:
    #             try:
    #                 weights_path = self.yolo_weights or os.path.join(os.path.expanduser('~'), 'alicia_ws', 'best.pt')
    #                 self.yolo = YOLO(weights_path)
    #                 self.get_logger().info(f'{log_prefix}: YOLO enabled, weights={weights_path}')
    #             except Exception as e:
    #                 self.get_logger().warn(f'{log_prefix}: failed to load YOLO ({e}), keep HSV mode')
    #                 self.use_yolo = False
    #                 self.yolo = None
    #                 return False
    #         self.use_yolo = True
    #         return True

    #     # Disable YOLO and free model object.
    #     self.use_yolo = False
    #     self.yolo = None
    #     self.get_logger().info(f'{log_prefix}: YOLO disabled, fallback HSV mode')
    #     return True

    def _fit_plane_ransac(self,
                          points_3d: np.ndarray,
                          distance_threshold: float = 0.015,
                          max_iterations: int = 50,
                          inlier_ratio_threshold: float = 0.8):
        num_points = points_3d.shape[0]
        if num_points < 10:
            return None, None

        max_sample_points = 1000
        if num_points > max_sample_points:
            sample_idx = np.random.choice(num_points,
                                          max_sample_points,
                                          replace=False)
            ransac_points = points_3d[sample_idx]
            ransac_num = max_sample_points
        else:
            ransac_points = points_3d
            ransac_num = num_points

        best_inlier_mask = None
        max_inlier_count = 0
        best_normal = None
        best_p1 = None

        random_indices = np.random.randint(0,
                                           ransac_num,
                                           size=(max_iterations, 3))

        for i in range(max_iterations):
            idx = random_indices[i]
            if idx[0] == idx[1] or idx[1] == idx[2] or idx[0] == idx[2]:
                continue

            p1, p2, p3 = ransac_points[idx]

            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)

            if norm < 1e-6:
                continue
            normal = normal / norm

            distances = np.abs(np.dot(ransac_points - p1, normal))

            inlier_mask = distances < distance_threshold
            inlier_count = np.sum(inlier_mask)

            if inlier_count > max_inlier_count:
                max_inlier_count = inlier_count
                best_inlier_mask = inlier_mask
                best_normal = normal
                best_p1 = p1

                if inlier_count / ransac_num > 0.90:
                    break

        inlier_ratio = float(max_inlier_count) / ransac_num

        if (best_inlier_mask is None or max_inlier_count < 15 or
                inlier_ratio < inlier_ratio_threshold):
            return None, None

        final_distances = np.abs(np.dot(points_3d - best_p1, best_normal))
        final_inlier_mask = final_distances < distance_threshold
        inlier_points = points_3d[final_inlier_mask]

        if len(inlier_points) < 15:
            return None, None

        centroid = np.mean(inlier_points, axis=0)
        centered_points = inlier_points - centroid

        try:
            _, _, Vt = np.linalg.svd(centered_points, full_matrices=False)
            final_normal = Vt[2, :]
        except np.linalg.LinAlgError:
            self.get_logger().warn('Plane ransac fitting failed.')
            return None, None

        if final_normal[2] > 0:
            final_normal = -final_normal

        return centroid, final_normal

    def _get_global_plane_from_boxes(self, boxes):
        if self.depth_image is None or self.camera_matrix is None or not boxes:
            return None, None

        h_img, w_img = self.depth_image.shape[:2]
        all_points_3d = []

        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx_cam = self.camera_matrix[0, 2]
        cy_cam = self.camera_matrix[1, 2]
        max_mm = float(self.depth_max_m) * 1000.0

        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box]

            pad_x = max(10, int((x2 - x1) * 0.20))
            pad_y = max(10, int((y2 - y1) * 0.20))

            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w_img - 1, x2 + pad_x)
            y2 = min(h_img - 1, y2 + pad_y)

            roi_depth = self.depth_image[y1:y2 + 1, x1:x2 + 1]
            if roi_depth.size == 0:
                continue

            valid_mask = (roi_depth > 0) & (roi_depth <= max_mm)
            if np.sum(valid_mask) < 10:
                continue

            ys_roi, xs_roi = np.where(valid_mask)
            z_m = roi_depth[valid_mask].astype(np.float32) / 1000.0
            xs_abs = xs_roi + x1
            ys_abs = ys_roi + y1

            x_3d = (xs_abs - cx_cam) * z_m / fx
            y_3d = (ys_abs - cy_cam) * z_m / fy
            pts = np.vstack((x_3d, y_3d, z_m)).T
            all_points_3d.append(pts)

        if not all_points_3d:
            return None, None

        points_3d = np.vstack(all_points_3d)

        centroid, normal = self._fit_plane_ransac(
            points_3d,
            distance_threshold=0.02,
            max_iterations=200,
            inlier_ratio_threshold=0.8 
        )
        return centroid, normal

    def _get_3d_by_plane_fitting(self, cx, cy, box):

        if self.depth_image is None or self.camera_matrix is None or box is None:
            return None, None

        h_img, w_img = self.depth_image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]

        pad_x = max(5, int((x2 - x1) * 0.10))
        pad_y = max(5, int((y2 - y1) * 0.10))

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w_img - 1, x2 + pad_x)
        y2 = min(h_img - 1, y2 + pad_y)

        roi_depth = self.depth_image[y1:y2 + 1, x1:x2 + 1]
        if roi_depth.size == 0:
            return None, None

        max_mm = float(self.depth_max_m) * 1000.0
        valid_mask = (roi_depth > 0) & (roi_depth <= max_mm)

        if np.sum(valid_mask) < 20:
            return None, None

        ys_roi, xs_roi = np.where(valid_mask)
        z_m = roi_depth[valid_mask].astype(np.float32) / 1000.0

        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx_cam = self.camera_matrix[0, 2]
        cy_cam = self.camera_matrix[1, 2]

        xs_abs = xs_roi + x1
        ys_abs = ys_roi + y1

        x_3d = (xs_abs - cx_cam) * z_m / fx
        y_3d = (ys_abs - cy_cam) * z_m / fy
        points_3d = np.vstack((x_3d, y_3d, z_m)).T

        centroid, normal = self._fit_plane_ransac(points_3d,
                                                  distance_threshold=0.02,
                                                  max_iterations=100,
                                                  inlier_ratio_threshold=0.8)

        if centroid is None or normal is None:
            return None, None

        ray = np.array([(cx - cx_cam) / fx, (cy - cy_cam) / fy, 1.0])
        n_dot_ray = np.dot(normal, ray)

        if abs(n_dot_ray) < 1e-6:
            return None, None

        t = np.dot(normal, centroid) / n_dot_ray

        if t <= 0 or t > self.depth_max_m:
            return None, None

        return t * ray, normal

    def _synchronized_callback(self, color_msg, depth_msg):
        if not self.camera_info_received:
            return
        # self.get_logger().info(f'Sync callback.')

        try:
            cv_image = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
            self.depth_image = self.bridge.imgmsg_to_cv2(
                depth_msg, 'passthrough')

            analysis_bgr = cv_image.copy(
            ) if self.analyze_button_brightness else None

            detections = self._detect_cubes(cv_image)
            self._process_detections(detections,
                                     cv_image,
                                     color_msg.header,
                                     analysis_bgr=analysis_bgr)

            if getattr(self, 'show_image', False):
                cv2.imshow('Cube Detection (Synced)', cv_image)
                cv2.waitKey(1)

            detection_msg = self.bridge.cv2_to_imgmsg(cv_image, 'bgr8')
            detection_msg.header = color_msg.header
            self.pub_detection_image.publish(detection_msg)

        except Exception as e:
            self.get_logger().error(f'Sync callback error: {e}')

    def _on_set_use_yolo(self, request: SetBool.Request,
                         response: SetBool.Response):
        enable = bool(request.data)

        if enable:
            if self.yolo is not None:
                self.use_yolo = True
                response.success = True
                response.message = "YOLO inference ENABLED"
                self.get_logger().info(
                    "Service triggered: YOLO inference ENABLED")
            else:
                self.use_yolo = False
                response.success = False
                response.message = "YOLO model was not pre-loaded at startup!"
                self.get_logger().warn(
                    "Service triggered: Tried to enable YOLO, but model is None"
                )
        else:
            self.use_yolo = False
            response.success = True
            response.message = "YOLO inference DISABLED (HSV fallback mode)"
            self.get_logger().info("Service triggered: YOLO inference DISABLED")

        return response

    def _declare_parameters(self):
        """Declare ROS parameters"""
        self.declare_parameter('config_file', '')
        self.declare_parameter('depth_mode', False)
        self.declare_parameter('show_image', True)
        # YOLO replace HSV detection (optional)
        self.declare_parameter('use_yolo', False)
        self.declare_parameter('yolo_weights', '')
        self.declare_parameter('camera_frame', 'camera_color_optical_frame')
        self.declare_parameter('base_frame', 'base_link')

        # Camera topics
        self.declare_parameter('color_topic', '/camera/color/image_raw')
        self.declare_parameter('color_info_topic', '/camera/color/camera_info')
        self.declare_parameter('depth_topic', '/camera/depth/image_raw')
        self.declare_parameter('depth_info_topic', '/camera/depth/camera_info')
        # 深度反投影鲁棒性：窗口半径（像素），用于取中位深度而非单像素
        self.declare_parameter('depth_window_radius_px', 4)
        # 深度最大有效距离（米），超出丢弃
        self.declare_parameter('depth_max_m', 5.0)

        # Calibration file
        self.declare_parameter('calibration_file',
                               'hand_eye_calibration_result.yaml')

        # Optional: ring brightness -> lit/unlit (same idea as elevator_button SDK; uses color BGR only)
        self.declare_parameter('analyze_button_brightness', True)
        self.declare_parameter('button_brightness_min_ring_v', 140.0)
        self.declare_parameter('button_brightness_min_contrast', 18.0)
        self.declare_parameter('button_brightness_min_ratio', 1.15)
        self.declare_parameter('button_brightness_use_yellow_mask', True)
        self.declare_parameter('button_brightness_smooth', True)
        self.declare_parameter('button_brightness_smooth_alpha', 0.4)
        self.declare_parameter('button_brightness_smooth_on', 0.55)
        self.declare_parameter('button_brightness_smooth_off', 0.45)

    def _get_parameters(self):
        """Get parameter values"""
        self.config_file = self.get_parameter('config_file').value
        self.depth_mode = self.get_parameter('depth_mode').value
        self.show_image = self.get_parameter('show_image').value
        self.use_yolo = self.get_parameter('use_yolo').value
        self.yolo_weights = self.get_parameter('yolo_weights').value
        self.camera_frame = self.get_parameter('camera_frame').value
        self.base_frame = self.get_parameter('base_frame').value

        self.color_topic = self.get_parameter('color_topic').value
        self.color_info_topic = self.get_parameter('color_info_topic').value
        self.depth_topic = self.get_parameter('depth_topic').value
        self.depth_info_topic = self.get_parameter('depth_info_topic').value

        self.depth_window_radius_px = int(
            self.get_parameter('depth_window_radius_px').value)
        self.depth_max_m = float(self.get_parameter('depth_max_m').value)

        self.calibration_file = self.get_parameter('calibration_file').value

        self.analyze_button_brightness = bool(
            self.get_parameter('analyze_button_brightness').value)
        self.button_brightness_min_ring_v = float(
            self.get_parameter('button_brightness_min_ring_v').value)
        self.button_brightness_min_contrast = float(
            self.get_parameter('button_brightness_min_contrast').value)
        self.button_brightness_min_ratio = float(
            self.get_parameter('button_brightness_min_ratio').value)
        self.button_brightness_use_yellow_mask = bool(
            self.get_parameter('button_brightness_use_yellow_mask').value)
        self.button_brightness_smooth = bool(
            self.get_parameter('button_brightness_smooth').value)
        self.button_brightness_smooth_alpha = float(
            self.get_parameter('button_brightness_smooth_alpha').value)
        self.button_brightness_smooth_on = float(
            self.get_parameter('button_brightness_smooth_on').value)
        self.button_brightness_smooth_off = float(
            self.get_parameter('button_brightness_smooth_off').value)

        # Load config file if provided
        self.config = self._load_config()

        # Color detection parameters
        self.color_ranges = self.config.get(
            'color_ranges', {
                'green': {
                    'lower': [35, 80, 80],
                    'upper': [85, 255, 255]
                },
                'blue': {
                    'lower': [90, 80, 80],
                    'upper': [130, 255, 255]
                }
            })

        detection = self.config.get('detection', {})
        self.min_area = detection.get('min_area', 150)
        self.max_area = detection.get('max_area', 10000)
        self.min_solidity = detection.get('min_solidity', 0.8)
        self.aspect_ratio_min = detection.get('aspect_ratio_min', 0.7)
        self.aspect_ratio_max = detection.get('aspect_ratio_max', 1.4)
        self.clahe_clip_limit = detection.get('clahe_clip_limit', 2.0)
        self.clahe_tile_size = tuple(detection.get('clahe_tile_size', [8, 8]))

        # A4 paper parameters
        a4 = self.config.get('a4_paper', {})
        self.a4_width = a4.get('width', 0.297)
        self.a4_height = a4.get('height', 0.210)

        # Cube size
        cube = self.config.get('cube', {})
        self.cube_size = cube.get('size', 0.020)

    def _load_config(self):
        """Load configuration from YAML file"""
        config = {}

        if self.config_file and os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = yaml.safe_load(f) or {}
                self.get_logger().info(
                    f'Loaded config from: {self.config_file}')
            except Exception as e:
                self.get_logger().warn(f'Failed to load config: {e}')
        else:
            # Try to find config in package share directory
            try:
                pkg_share = get_package_share_directory('alicia_d_cube_sort')
                default_config = os.path.join(pkg_share, 'config',
                                              'cube_sorting.yaml')
                if os.path.exists(default_config):
                    with open(default_config, 'r') as f:
                        config = yaml.safe_load(f) or {}
                    self.get_logger().info(
                        f'Loaded default config from: {default_config}')
            except Exception:
                pass

        return config

    def _load_calibration(self):
        """Load hand-eye calibration data"""
        calibration_path = self.calibration_file

        # Try to find the calibration file
        if not os.path.isabs(calibration_path):
            try:
                # Look in alicia_d_calibration package
                pkg_share = get_package_share_directory('alicia_d_calibration')
                workspace_root = os.path.abspath(
                    os.path.join(pkg_share, '..', '..', '..', '..'))
                calibration_path = os.path.join(workspace_root, 'src',
                                                'alicia_d_calibration',
                                                'config', self.calibration_file)
            except Exception:
                pass

        if not os.path.exists(calibration_path):
            self.get_logger().error(
                f'Calibration file not found: {calibration_path}')
            return

        try:
            with open(calibration_path, 'r') as f:
                calib_data = yaml.safe_load(f)

            hand_eye = calib_data.get('hand_eye_calibration', {})
            transform = hand_eye.get('transform', {})

            # Get translation
            trans = transform.get('translation', {})
            t = np.array(
                [trans.get('x', 0),
                 trans.get('y', 0),
                 trans.get('z', 0)])

            # Get rotation (quaternion)
            rot = transform.get('rotation', {}).get('quaternion', {})
            q = [
                rot.get('x', 0),
                rot.get('y', 0),
                rot.get('z', 0),
                rot.get('w', 1)
            ]

            # Build transformation matrix
            r = R.from_quat(q)
            self.T_gripper_camera = np.eye(4)
            self.T_gripper_camera[:3, :3] = r.as_matrix()
            self.T_gripper_camera[:3, 3] = t

            self.extrinsics_loaded = True
            self.get_logger().info(
                f'Loaded calibration from: {calibration_path}')

        except Exception as e:
            self.get_logger().error(f'Failed to load calibration: {e}')

    def _print_startup_info(self):
        """Print startup information including camera parameters"""
        self.get_logger().info('=' * 60)
        self.get_logger().info('Cube Detection Node Started')
        self.get_logger().info('=' * 60)
        self.get_logger().info(
            f'3D Mode: {"Depth Camera" if self.depth_mode else "A4 Paper Plane"}'
        )
        self.get_logger().info(f'Color Topic: {self.color_topic}')
        self.get_logger().info(f'Camera Info Topic: {self.color_info_topic}')
        if self.depth_mode:
            self.get_logger().info(f'Depth Topic: {self.depth_topic}')
        self.get_logger().info(f'Show Image: {self.show_image}')
        self.get_logger().info(
            f'Button brightness (lit/unlit): {self.analyze_button_brightness} '
            f'(set analyze_button_brightness:=false to disable)')
        self.get_logger().info('-' * 60)

        # Print color ranges
        self.get_logger().info('Color Detection Ranges (HSV):')
        for color, ranges in self.color_ranges.items():
            self.get_logger().info(
                f'  {color}: [{ranges["lower"]}] - [{ranges["upper"]}]')

        # Print calibration info
        if self.extrinsics_loaded:
            self.get_logger().info('-' * 60)
            self.get_logger().info('Hand-Eye Calibration (Extrinsics):')
            self.get_logger().info(
                f'  T_gripper_camera translation: {self.T_gripper_camera[:3, 3]}'
            )
            euler = R.from_matrix(self.T_gripper_camera[:3, :3]).as_euler(
                'xyz', degrees=True)
            self.get_logger().info(
                f'  T_gripper_camera rotation (deg): {euler}')
        else:
            self.get_logger().warn('Hand-eye calibration NOT loaded!')

        self.get_logger().info('=' * 60)

    def _camera_info_callback(self, msg: CameraInfo):
        """Process camera info message"""
        if not self.camera_info_received:
            self.camera_matrix = np.array(msg.k).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d)
            self.camera_info_received = True

            # Print camera intrinsics
            self.get_logger().info('=' * 60)
            self.get_logger().info('Camera Intrinsics Received:')
            self.get_logger().info(f'  fx: {self.camera_matrix[0, 0]:.2f}')
            self.get_logger().info(f'  fy: {self.camera_matrix[1, 1]:.2f}')
            self.get_logger().info(f'  cx: {self.camera_matrix[0, 2]:.2f}')
            self.get_logger().info(f'  cy: {self.camera_matrix[1, 2]:.2f}')
            self.get_logger().info(f'  Distortion: {self.dist_coeffs}')
            self.get_logger().info('=' * 60)

    def _depth_info_callback(self, msg: CameraInfo):
        """Process depth camera info"""
        if not self.depth_info_received:
            self.depth_info_received = True
            self.get_logger().info('Depth camera info received')

    def _depth_image_callback(self, msg: Image):
        """Process depth image"""
        try:
            # Convert to numpy array (16UC1 format, values in mm)
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, 'passthrough')
        except Exception as e:
            self.get_logger().error(f'Depth image conversion error: {e}')

    def _color_image_callback(self, msg: Image):
        """Process color image and detect cubes"""
        if not self.camera_info_received:
            return

        try:
            # Convert ROS image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            # Clean copy for ring-brightness (avoids bias from boxes drawn in _detect_cubes)
            analysis_bgr = cv_image.copy(
            ) if self.analyze_button_brightness else None

            # Detect A4 paper for plane estimation (if not using depth mode)
            if not self.depth_mode:
                self._detect_a4_plane(cv_image)

            # Detect colored cubes
            detections = self._detect_cubes(cv_image)

            # Estimate 3D positions and publish
            self._process_detections(detections,
                                     cv_image,
                                     msg.header,
                                     analysis_bgr=analysis_bgr)

            # Show visualization (can raise cv2.error without DISPLAY)
            if self.show_image:
                try:
                    cv2.imshow('Cube Detection', cv_image)
                    cv2.waitKey(1)
                except cv2.error as e:
                    if not self._imshow_warned:
                        self.get_logger().error(
                            f'OpenCV imshow failed: {e}. Disabling show_image; use /vision/detection_image or fix DISPLAY.'
                        )
                        self._imshow_warned = True
                    self.show_image = False

            # Publish detection image
            try:
                detection_msg = self.bridge.cv2_to_imgmsg(cv_image, 'bgr8')
                detection_msg.header = msg.header
                self.pub_detection_image.publish(detection_msg)
            except Exception:
                pass

        except Exception as e:
            self.get_logger().error(f'Image processing error: {e}')

    def _detect_a4_plane(self, image):
        """Detect A4 paper and estimate plane"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection
        edges = cv2.Canny(blurred, 75, 200)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return

        # Sort by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

            if len(approx) == 4:
                # Found quadrilateral - assume it's A4 paper
                corners = approx.reshape(-1, 2).astype(np.float32)
                corners = self._order_points_clockwise(corners)

                # Estimate plane from corners
                plane = self._estimate_plane_from_rectangle(
                    corners, self.a4_width, self.a4_height)

                if plane is not None:
                    self.a4_plane = plane
                    # Draw A4 outline
                    cv2.polylines(image, [corners.astype(int)], True,
                                  (0, 255, 255), 2)
                    for pt in corners:
                        cv2.circle(image, tuple(pt.astype(int)), 5, (0, 0, 255),
                                   -1)
                break

    def _order_points_clockwise(self, pts):
        """Order points in clockwise order: TL, TR, BR, BL"""
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        order = np.argsort(angles)
        ordered = pts[order]

        # Find top-left (smallest x + y sum)
        sums = ordered.sum(axis=1)
        tl_idx = np.argmin(sums)

        # Rotate to start from top-left
        ordered = np.roll(ordered, -tl_idx, axis=0)

        return ordered

    def _estimate_plane_from_rectangle(self, corners, width, height):
        """Estimate plane from rectangle corners using solvePnP"""
        if self.camera_matrix is None:
            return None

        # Determine orientation based on pixel dimensions
        w_px = np.linalg.norm(corners[1] - corners[0])
        h_px = np.linalg.norm(corners[2] - corners[1])

        if h_px > w_px:
            width, height = height, width

        # 3D object points (rectangle on Z=0 plane)
        obj_points = np.array(
            [[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]],
            dtype=np.float32)

        img_points = corners.reshape(-1, 1, 2)

        # Solve PnP
        success, rvec, tvec = cv2.solvePnP(obj_points,
                                           img_points,
                                           self.camera_matrix,
                                           self.dist_coeffs,
                                           flags=cv2.SOLVEPNP_ITERATIVE)

        if not success:
            return None

        # Convert to rotation matrix
        R_mat, _ = cv2.Rodrigues(rvec)

        # Plane normal (Z-axis of the plane in camera frame)
        normal = R_mat[:, 2]

        # A point on the plane (center)
        center_3d = R_mat @ np.array([width / 2, height / 2, 0
                                     ]) + tvec.flatten()

        return (normal, center_3d, corners)

    def _pixel_to_plane_point(self, u, v, normal, plane_point):
        """Convert pixel coordinates to 3D point on plane"""
        if self.camera_matrix is None:
            return None

        # Camera ray direction
        K_inv = np.linalg.inv(self.camera_matrix)
        ray = K_inv @ np.array([u, v, 1.0])
        ray = ray / np.linalg.norm(ray)

        # Plane equation: n · (P - P0) = 0
        # Ray: P = t * ray
        # Solve: n · (t * ray - P0) = 0 => t = (n · P0) / (n · ray)
        n_dot_ray = np.dot(normal, ray)
        if abs(n_dot_ray) < 1e-6:
            return None

        t = np.dot(normal, plane_point) / n_dot_ray
        if t < 0:
            return None

        return t * ray

    def _detect_cubes(self, image):
        """Detect objects in image. If YOLO enabled -> 'buttons', else HSV -> mapped to 'buttons'."""
        # Path 1: YOLO
        if self.use_yolo and self.yolo is not None:
            detections = {'buttons': []}
            yolo_conf_th = 0.55
            try:
                results = self.yolo(image,
                                    conf=yolo_conf_th,
                                    iou=0.45,
                                    verbose=False)
                if results and len(results) > 0:
                    res = results[0]
                    names = res.names if hasattr(res, 'names') else {}
                    boxes = getattr(res, 'boxes', None)
                    if boxes is not None:
                        for i in range(len(boxes)):
                            box = boxes[i]
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            conf = float(box.conf[0]) if hasattr(
                                box, 'conf') else 0.0
                            if conf < yolo_conf_th:
                                continue
                            cls_id = int(box.cls[0]) if hasattr(box,
                                                                'cls') else -1
                            cls_name = names.get(
                                cls_id, str(cls_id)) if isinstance(
                                    names, dict) else str(cls_id)
                            cx = (x1 + x2) / 2.0
                            cy = (y1 + y2) / 2.0
                            # visualize
                            cv2.rectangle(image, (int(x1), int(y1)),
                                          (int(x2), int(y2)), (0, 255, 0), 2)
                            cv2.circle(image, (int(cx), int(cy)), 4,
                                       (0, 0, 255), -1)
                            cv2.putText(image, f'{cls_name}:{conf:.2f}',
                                        (int(x1), max(0,
                                                      int(y1) - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                        (0, 255, 0), 1)
                            detections['buttons'].append({
                                'center_px': (float(cx), float(cy)),
                                'box': (int(x1), int(y1), int(x2), int(y2)),
                                'area': float(max(0.0, (x2 - x1) * (y2 - y1))),
                                'cls': cls_name,
                                'conf': conf
                            })
            except Exception as e:
                self.get_logger().error(f'YOLO detect error: {e}')
            return detections

        # Path 2: use_yolo is disabled -> keep vision pipeline alive but skip HSV detection.
        # This mode is used for prewarm/preview (camera stream ready, low CPU load).
        if not getattr(self, 'use_yolo', False):
            return {'buttons': []}

        # Path 3: fallback HSV mapped to 'buttons' (kept for robustness).
        detections = {'buttons': []}

        # Get image brightness for adaptive thresholds
        brightness = np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

        # Apply gamma correction for low light
        if brightness < 127.5:
            gamma = 1.7 if brightness >= 76.5 else 2.0
            inv_gamma = 1.0 / gamma
            table = np.array([
                ((i / 255.0)**inv_gamma) * 255 for i in np.arange(256)
            ]).astype('uint8')
            image_processed = cv2.LUT(image, table)
        else:
            image_processed = image.copy()

        # Convert to HSV
        hsv = cv2.cvtColor(image_processed, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit,
                                tileGridSize=self.clahe_tile_size)
        v = clahe.apply(v)
        s = clahe.apply(s)
        hsv = cv2.merge([h, s, v])

        # Detect each color
        for color_name, ranges in self.color_ranges.items():
            lower = np.array(ranges['lower'], dtype=np.uint8)
            upper = np.array(ranges['upper'], dtype=np.uint8)

            # Create mask
            mask = cv2.inRange(hsv, lower, upper)

            # Clean up mask
            mask = cv2.medianBlur(mask, 5)
            mask = cv2.GaussianBlur(mask, (3, 3), 0)

            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
            mask = cv2.morphologyEx(mask,
                                    cv2.MORPH_OPEN,
                                    kernel_open,
                                    iterations=1)
            mask = cv2.morphologyEx(mask,
                                    cv2.MORPH_CLOSE,
                                    kernel_close,
                                    iterations=1)

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_area or area > self.max_area:
                    continue

                # Check solidity
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                if hull_area <= 0:
                    continue
                solidity = area / hull_area
                if solidity < self.min_solidity:
                    continue

                # Get bounding box
                rect = cv2.minAreaRect(hull)
                (cx, cy), (w, h), angle = rect

                # Check aspect ratio
                if h > 0:
                    aspect = w / h if w > h else h / w
                    if aspect < self.aspect_ratio_min or aspect > self.aspect_ratio_max:
                        continue

                # Valid detection
                box = cv2.boxPoints(rect).astype(int)
                cv2.polylines(image, [box], True, (0, 255, 0), 2)
                cv2.circle(image, (int(cx), int(cy)), 4, (0, 0, 255), -1)
                cv2.putText(image, color_name, (box[0][0], box[0][1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                # rotate rect -> AABB
                xs = [int(p[0]) for p in box]
                ys = [int(p[1]) for p in box]
                detections['buttons'].append({
                    'center_px': (float(cx), float(cy)),
                    'box': (min(xs), min(ys), max(xs), max(ys)),
                    'area': float(area),
                    'cls': color_name,
                    'conf': 1.0
                })

        return detections

    def _get_3d_position(self, cx, cy, box=None):
        """Get 3D position from pixel coordinates"""
        if self.depth_mode:
            return self._get_3d_from_depth(cx, cy, box=box)
        else:
            return self._get_3d_from_a4_plane(cx, cy)

    def _median_depth_m_at(self, x, y):
        """Median depth (meters) in a small window around pixel; None if invalid."""
        if self.depth_image is None:
            return None
        h, w = self.depth_image.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return None
        r = max(0, int(self.depth_window_radius_px))
        x0 = max(0, x - r)
        x1 = min(w - 1, x + r)
        y0 = max(0, y - r)
        y1 = min(h - 1, y + r)
        window = self.depth_image[y0:y1 + 1, x0:x1 + 1]
        valid = window[window > 0]
        if valid.size == 0:
            return None
        depth_m = float(np.median(valid)) / 1000.0
        if depth_m <= 0.0 or depth_m > self.depth_max_m:
            return None
        return depth_m

    def _find_nearest_valid_depth_pixel_in_box(self, cx, cy, box):
        """
        Find nearest valid depth pixel inside bbox when center depth is invalid.
        Returns (x, y) pixel or None.
        """
        if self.depth_image is None or box is None:
            return None
        h, w = self.depth_image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 < x1 or y2 < y1:
            return None

        roi = self.depth_image[y1:y2 + 1, x1:x2 + 1]
        if roi.size == 0:
            return None
        max_mm = float(self.depth_max_m) * 1000.0
        valid_mask = (roi > 0) & (roi <= max_mm)
        if not np.any(valid_mask):
            return None

        ys, xs = np.where(valid_mask)
        xs_abs = xs + x1
        ys_abs = ys + y1
        dx = xs_abs.astype(np.float64) - float(cx)
        dy = ys_abs.astype(np.float64) - float(cy)
        idx = int(np.argmin(dx * dx + dy * dy))
        return int(xs_abs[idx]), int(ys_abs[idx])

    def _get_3d_from_depth(self, cx, cy, box=None):
        """Get 3D position using depth camera"""
        if self.depth_image is None:
            return None

        # Get depth value at pixel
        x, y = int(round(cx)), int(round(cy))
        h, w = self.depth_image.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return None

        depth_m = self._median_depth_m_at(x, y)
        if depth_m is None and box is not None:
            fallback_px = self._find_nearest_valid_depth_pixel_in_box(
                cx, cy, box)
            if fallback_px is not None:
                x, y = fallback_px
                depth_m = self._median_depth_m_at(x, y)
        if depth_m is None:
            return None

        # Back-project to 3D
        if self.camera_matrix is None:
            return None

        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx_cam = self.camera_matrix[0, 2]
        cy_cam = self.camera_matrix[1, 2]

        # Use the actual pixel used for depth (center or fallback pixel inside bbox)
        x_3d = (x - cx_cam) * depth_m / fx
        y_3d = (y - cy_cam) * depth_m / fy
        z_3d = depth_m

        return np.array([x_3d, y_3d, z_3d])

    def _get_3d_from_a4_plane(self, cx, cy):
        """Get 3D position using A4 paper plane reference"""
        if self.a4_plane is None:
            return None

        normal, plane_point, _ = self.a4_plane
        return self._pixel_to_plane_point(cx, cy, normal, plane_point)

    def _transform_to_base(self, pos_camera, header):
        """
        Transform position from camera optical frame to base frame.
        
        Args:
            pos_camera: 3D position in camera optical frame (numpy array)
            
        Returns:
            3D position in base frame (numpy array) or None if transform failed
        """
        try:
            # Get transform from camera to base
            transform = self.tf_buffer.lookup_transform(self.base_frame,
                                                        self.camera_frame,
                                                        rclpy.time.Time())

            if not self.tf_ready:
                self.tf_ready = True
                self.get_logger().info(
                    f'TF transform ready: {self.camera_frame} -> {self.base_frame}'
                )

            # Extract translation and rotation
            t = transform.transform.translation
            r = transform.transform.rotation

            # Convert quaternion to rotation matrix
            rot = R.from_quat([r.x, r.y, r.z, r.w])

            # Transform point: P_base = R * P_camera + T
            p_camera = np.array(pos_camera)
            p_base = rot.apply(p_camera) + np.array([t.x, t.y, t.z])

            return p_base

        except TransformException as e:
            if self.tf_ready:
                self.get_logger().warn(f'TF transform failed: {e}')
            return None

    def _analyze_button_ring_brightness(
        self,
        frame: np.ndarray,
        bbox: List[int],
        *,
        ring_inner_ratio: float = 0.55,
        ring_outer_ratio: float = 0.95,
        center_ratio: float = 0.35,
        min_ring_v: float = 140.0,
        min_contrast: float = 18.0,
        min_ratio: float = 1.15,
        blur_ksize: int = 3,
        use_yellow_mask: bool = True,
        yellow_h_low: int = 18,
        yellow_h_high: int = 38,
        yellow_s_min: int = 80,
    ) -> Dict[str, Any]:
        """
        Ring vs center brightness in HSV (V) inside bbox — lit elevator button heuristic.
        Same core logic as elevator_button.py; does not use depth.
        """
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]

        x1 = max(0, min(w_img - 1, x1))
        y1 = max(0, min(h_img - 1, y1))
        x2 = max(0, min(w_img, x2))
        y2 = max(0, min(h_img, y2))

        if x2 - x1 < 12 or y2 - y1 < 12:
            return {
                'ring_brightness': 0.0,
                'center_brightness': 0.0,
                'brightness_contrast': 0.0,
                'brightness_score': 0.0,
                'is_lit': False,
                'brightness_valid': False,
            }

        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2].astype(np.float32)
        if blur_ksize and blur_ksize >= 3 and blur_ksize % 2 == 1:
            v_channel = cv2.GaussianBlur(v_channel, (blur_ksize, blur_ksize), 0)

        h, w = v_channel.shape[:2]
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx)**2 + (yy - cy)**2)

        base_r = min(h, w) * 0.5
        inner_r = max(1.0, base_r * ring_inner_ratio)
        outer_r = max(inner_r + 1.0, base_r * ring_outer_ratio)
        center_r = max(1.0, base_r * center_ratio)

        ring_mask = (dist >= inner_r) & (dist <= outer_r)
        center_mask = dist <= center_r

        if not np.any(ring_mask) or not np.any(center_mask):
            return {
                'ring_brightness': 0.0,
                'center_brightness': 0.0,
                'brightness_contrast': 0.0,
                'brightness_score': 0.0,
                'is_lit': False,
                'brightness_valid': False,
            }

        ring_vals = v_channel[ring_mask]
        center_vals = v_channel[center_mask]

        if use_yellow_mask:
            h_channel = hsv[:, :, 0]
            s_channel = hsv[:, :, 1]
            yellow_mask = ((h_channel >= yellow_h_low) &
                           (h_channel <= yellow_h_high) &
                           (s_channel >= yellow_s_min))
            ring_yellow = ring_mask & yellow_mask
            center_yellow = center_mask & yellow_mask

            if ring_yellow.any() and center_yellow.any():
                ring_vals = v_channel[ring_yellow]
                center_vals = v_channel[center_yellow]

        ring_mean = float(ring_vals.mean())
        center_mean = float(center_vals.mean())
        ring_median = float(np.median(ring_vals))
        center_median = float(np.median(center_vals))

        contrast = ring_mean - center_mean
        contrast_med = ring_median - center_median
        ratio = ring_mean / max(1.0, center_mean)

        ring_term = max(0.0, min(1.0, (ring_mean - min_ring_v) / 80.0))
        contrast_term = max(0.0, min(1.0, (contrast - min_contrast) / 40.0))
        ratio_term = max(0.0, min(1.0, (ratio - min_ratio) / 0.5))

        score = 0.45 * ring_term + 0.35 * contrast_term + 0.20 * ratio_term
        is_lit = bool(
            ring_mean >= min_ring_v and
            (contrast >= min_contrast or contrast_med >= min_contrast * 0.8) and
            ratio >= min_ratio)

        return {
            'ring_brightness': round(ring_mean, 2),
            'center_brightness': round(center_mean, 2),
            'brightness_contrast': round(contrast, 2),
            'brightness_ratio': round(ratio, 3),
            'brightness_score': round(score, 3),
            'is_lit': is_lit,
            'brightness_valid': True,
        }

    def _transform_to_base_with_normal(self, pos_camera, normal_camera, header):
        try:
            transform = self.tf_buffer.lookup_transform(self.base_frame,
                                                        self.camera_frame,
                                                        rclpy.time.Time())

            if not self.tf_ready:
                self.tf_ready = True
                self.get_logger().info(
                    f'TF transform ready: {self.camera_frame} -> {self.base_frame}'
                )

            t = transform.transform.translation
            r = transform.transform.rotation
            rot = R.from_quat([r.x, r.y, r.z, r.w])

            p_camera = np.array(pos_camera)
            p_base = rot.apply(p_camera) + np.array([t.x, t.y, t.z])

            n_camera = np.array(normal_camera)
            n_base = rot.apply(n_camera)
            n_base = n_base / np.linalg.norm(n_base)

            return p_base, n_base

        except TransformException as e:
            if self.tf_ready:
                self.get_logger().warn(f'TF transform failed: {e}')
            return None, None

    def _process_detections(self,
                            detections,
                            image,
                            header,
                            analysis_bgr: Optional[np.ndarray] = None):
        """Process detections, transform to base frame, and publish pose arrays"""
        # Unified PoseArray in BASE frame
        poses_all = PoseArray()
        poses_all.header = Header()
        poses_all.header.stamp = header.stamp
        poses_all.header.frame_id = self.base_frame
        # Rich info payload
        info_items = []

        # Check TF availability once
        tf_available = self.tf_ready or self._check_tf_available()

        if self.analyze_button_brightness and analysis_bgr is not None:
            self._brightness_frame_idx += 1


        all_boxes = []
        for _, dets in detections.items():
            for det in dets:
                if det.get('box') is not None:
                    all_boxes.append(det['box'])

        global_centroid, global_normal = None, None
        if self.depth_mode and len(all_boxes) > 0:
            global_centroid, global_normal = self._get_global_plane_from_boxes(all_boxes)

        for _, dets in detections.items():
            for det in dets:
                cx, cy = det['center_px']

                # Ring brightness (lit / not) on clean color frame — independent of depth_mode
                if self.analyze_button_brightness and analysis_bgr is not None and det.get(
                        'box') is not None:
                    bx = det['box']
                    bbox = [int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])]
                    bright_info = self._analyze_button_ring_brightness(
                        analysis_bgr,
                        bbox,
                        min_ring_v=self.button_brightness_min_ring_v,
                        min_contrast=self.button_brightness_min_contrast,
                        min_ratio=self.button_brightness_min_ratio,
                        use_yellow_mask=self.button_brightness_use_yellow_mask,
                    )
                    det.update(bright_info)

                pos_camera, normal_camera = None, None
                if self.depth_mode:
                    if global_centroid is not None and global_normal is not None:
                        fx = self.camera_matrix[0, 0]
                        fy = self.camera_matrix[1, 1]
                        cx_cam = self.camera_matrix[0, 2]
                        cy_cam = self.camera_matrix[1, 2]

                        ray = np.array([(cx - cx_cam) / fx, (cy - cy_cam) / fy, 1.0])
                        n_dot_ray = np.dot(global_normal, ray)

                        if abs(n_dot_ray) > 1e-6:
                            t = np.dot(global_normal, global_centroid) / n_dot_ray
                            if 0 < t <= self.depth_max_m:
                                pos_camera = t * ray
                                normal_camera = global_normal

                    if self.button_brightness_smooth and bright_info.get(
                            'brightness_valid', False):
                        cls_key = str(det.get('cls', ''))
                        key = (cls_key, int(float(cx) / 12.0),
                               int(float(cy) / 12.0))
                        prev = self._brightness_state.get(key)
                        raw_score = float(det.get('brightness_score', 0.0))
                        if prev is None:
                            ema = raw_score
                            is_lit = bool(det.get('is_lit', False))
                        else:
                            a = float(self.button_brightness_smooth_alpha)
                            ema = a * raw_score + (1.0 - a) * float(
                                prev.get('ema', raw_score))
                            is_lit = bool(prev.get('is_lit', False))
                            if ema >= float(self.button_brightness_smooth_on):
                                is_lit = True
                            elif ema <= float(
                                    self.button_brightness_smooth_off):
                                is_lit = False
                        det['brightness_score_raw'] = round(raw_score, 3)
                        det['brightness_score'] = round(ema, 3)
                        det['is_lit'] = is_lit
                        self._brightness_state[key] = {
                            'ema': ema,
                            'is_lit': is_lit,
                            'last_seen': self._brightness_frame_idx,
                        }

                # pos_camera, normal_camera = self._get_3d_by_plane_fitting(
                #     cx, cy, det.get('box'))
                if pos_camera is not None and normal_camera is not None:

                    pos_base, normal_base = self._transform_to_base_with_normal(
                        pos_camera, normal_camera, header)

                    if pos_base is not None and normal_base is not None:
                        pose = Pose()
                        pose.position.x = float(pos_base[0])
                        pose.position.y = float(pos_base[1])
                        pose.position.z = float(pos_base[2])

                        target_z = normal_base

                        up_vector = np.array([0.0, 0.0, 1.0])
                        if abs(np.dot(target_z, up_vector)) > 0.99:
                            up_vector = np.array([0.0, 1.0, 0.0])

                        target_x = np.cross(up_vector, target_z)
                        target_x = target_x / np.linalg.norm(target_x)
                        target_y = np.cross(target_z, target_x)

                        rot_mat = np.column_stack(
                            (target_x, target_y, target_z))
                        quat = R.from_matrix(rot_mat).as_quat()  # [x, y, z, w]

                        pose.orientation.x = float(quat[0])
                        pose.orientation.y = float(quat[1])
                        pose.orientation.z = float(quat[2])
                        pose.orientation.w = float(quat[3])

                        poses_all.poses.append(pose)
                        item: Dict[str, Any] = {'cls': det.get('cls', '')}
                        if self.analyze_button_brightness:
                            if 'is_lit' in det:
                                item['lit_state'] = 'ON' if bool(
                                    det.get('is_lit')) else 'OFF'
                            else:
                                item['lit_state'] = 'UNKNOWN'
                        item['conf'] = float(det.get('conf', 0.0))
                        item['center_px'] = {'x': float(cx), 'y': float(cy)}
                        item['box'] = {
                            'x1': int(det.get('box', (0, 0, 0, 0))[0]),
                            'y1': int(det.get('box', (0, 0, 0, 0))[1]),
                            'x2': int(det.get('box', (0, 0, 0, 0))[2]),
                            'y2': int(det.get('box', (0, 0, 0, 0))[3]),
                        }
                        item['base_pose'] = {
                            'x': float(pos_base[0]),
                            'y': float(pos_base[1]),
                            'z': float(pos_base[2]),
                            'nx': float(normal_base[0]),
                            'ny': float(normal_base[1]),
                            'nz': float(normal_base[2]),
                        }
                        if self.analyze_button_brightness:
                            for k in (
                                    'is_lit',
                                    'brightness_score',
                                    'brightness_score_raw',
                                    'brightness_valid',
                                    'ring_brightness',
                                    'center_brightness',
                                    'brightness_contrast',
                                    'brightness_ratio',
                            ):
                                if k in det:
                                    item[k] = det[k]
                        info_items.append(item)
                        cv2.putText(
                            image,
                            f'base: {pos_base[0]:.3f},{pos_base[1]:.3f},{pos_base[2]:.3f}',
                            (int(cx) + 10, int(cy) + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    else:
                        cv2.putText(
                            image,
                            f'cam: {pos_camera[0]:.3f},{pos_camera[1]:.3f},{pos_camera[2]:.3f}',
                            (int(cx) + 10, int(cy) + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 255), 1)
                if self.analyze_button_brightness and 'is_lit' in det:
                    lit_txt = 'ON' if det.get('is_lit') else 'OFF'
                    sc = float(det.get('brightness_score', 0.0))
                    cv2.putText(
                        image,
                        f'{lit_txt} ({sc:.2f})',
                        (int(cx) + 10, int(cy) + 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0) if det.get('is_lit') else (128, 128, 128),
                        1,
                    )

        if (self.analyze_button_brightness and self.button_brightness_smooth and
                self._brightness_state):
            expire_before = self._brightness_frame_idx - 30
            for k in [
                    kk for kk, v in self._brightness_state.items()
                    if v.get('last_seen', 0) < expire_before
            ]:
                self._brightness_state.pop(k, None)

        # Display mode and TF status on image
        mode_text = f"MODE: {'DEPTH' if self.depth_mode else 'A4_PLANE'}"
        cv2.putText(image, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)

        # Display TF status
        tf_status = "TF: OK" if self.tf_ready else "TF: WAITING"
        tf_color = (0, 255, 0) if self.tf_ready else (0, 0, 255)
        cv2.putText(image, tf_status, (image.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, tf_color, 2)

        # Display detection count
        total_count = len(poses_all.poses)
        cv2.putText(image, f"Detections: {total_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Display coordinate frame info
        cv2.putText(image, f"Frame: {self.base_frame}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # Publish unified topic (poses are in base_frame)
        self.pub_buttons.publish(poses_all)
        # Publish info if enabled
        if bool(self.get_parameter('publish_button_info').value):
            try:
                payload = {
                    'header': {
                        'frame_id': self.base_frame,
                        'stamp': {
                            'sec': int(getattr(header.stamp, 'sec', 0)),
                            'nanosec': int(getattr(header.stamp, 'nanosec', 0))
                        }
                    },
                    'detections': info_items
                }
                msg = String()
                msg.data = json.dumps(payload, ensure_ascii=False)
                self.pub_buttons_info.publish(msg)
            except Exception:
                pass

    def _check_tf_available(self):
        """Check if TF transform is available"""
        try:
            self.tf_buffer.lookup_transform(self.base_frame, self.camera_frame,
                                            rclpy.time.Time())
            self.tf_ready = True
            return True
        except TransformException:
            return False

    def shutdown(self):
        """Cleanup on shutdown"""
        if self.show_image:
            cv2.destroyAllWindows()


def _sanitize_argv_for_rclpy(argv):
    """
    Strip launch-arg leaks (e.g. depth_mode:=true) before rclpy.init.

    ros2 launch sometimes forwards KEY:=VALUE to every node; rcl treats them as
    remaps (deprecated form) and may warn or abort. Valid remaps look like
    /old_topic:=/new_topic or __node:=my_node.
    """
    if not argv:
        return argv
    out = [argv[0]]
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == '--ros-args':
            out.extend(argv[i:])
            break
        if ':=' in a and not a.startswith('-'):
            key, _, _ = a.partition(':=')
            if key.startswith('/') or key.startswith('__'):
                out.append(a)
        else:
            out.append(a)
        i += 1
    return out


def main(args=None):
    rclpy.init(args=args)
    node = CubeDetector()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
