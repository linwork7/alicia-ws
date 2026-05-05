#!/usr/bin/env python3
"""
Cube Sorting Node for Alicia D Robot

This node implements the cube sorting logic using MoveIt for robot control.
It subscribes to detected cube positions and executes pick-and-place operations
to sort cubes by color into designated drop zones.

Workflow:
1. Move to HOME position for detection
2. Wait for cube detection from cube_detection node
3. Pick up detected cubes by color priority (green first, then blue)
4. Place cubes at corresponding drop zones (GREEN -> DROP_POS_1, BLUE -> DROP_POS_2)
5. Repeat until all cubes are sorted

Usage:
1. Start the robot:
   ros2 launch alicia_d_moveit real_robot.launch.py gripper_type:=50mm

2. Start the camera:
   ros2 launch orbbec_camera gemini_335.launch.py

3. Start cube detection (in another terminal):
   ros2 launch alicia_d_cube_sort cube_detection.launch.py

4. Start cube sorting (in another terminal):
   ros2 launch alicia_d_cube_sort cube_sorting.launch.py

Author: Synria Robotics
Date: 2026-01
"""

import os
import sys
import yaml
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
import json

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from geometry_msgs.msg import PoseArray, Pose, PoseStamped, TransformStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from moveit_msgs.srv import GetPositionIK, GetMotionPlan
from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.msg import (
    PositionIKRequest, RobotState, Constraints, JointConstraint,
    MotionPlanRequest, WorkspaceParameters
)
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.msg import PositionConstraint, OrientationConstraint
from shape_msgs.msg import SolidPrimitive

import tf2_ros
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from ament_index_python.packages import get_package_share_directory


class CubeSorter(Node):
    """
    Cube Sorting Node using MoveIt
    
    Controls the robot arm to sort cubes by color using predefined positions.
    """
    
    def __init__(self):
        super().__init__('cube_sorter')
        
        # Declare and get parameters
        self._declare_parameters()
        self._get_parameters()
        
        # Load configuration
        self.config = self._load_config()
        self._load_positions()
        
        # Callback groups for async operations
        self.action_callback_group = ReentrantCallbackGroup()
        self.subscription_callback_group = ReentrantCallbackGroup()
        
        # Create Action Clients for MoveIt control
        self.arm_action_client = ActionClient(
            self, FollowJointTrajectory,
            '/Alicia_controller/follow_joint_trajectory',
            callback_group=self.action_callback_group)
        
        self.gripper_action_client = ActionClient(
            self, FollowJointTrajectory,
            '/Gripper_controller/follow_joint_trajectory',
            callback_group=self.action_callback_group)
        
        # Wait for action servers
        self.get_logger().info('Waiting for action servers...')
        self.arm_action_client.wait_for_server()
        self.gripper_action_client.wait_for_server()
        self.get_logger().info('Action servers connected!')
        
        # MoveGroup action client for reliable motion planning and execution
        self.move_group_client = ActionClient(
            self, MoveGroup, '/move_action',
            callback_group=self.action_callback_group)
        self.get_logger().info('Waiting for MoveGroup action server...')
        self.move_group_client.wait_for_server()
        self.get_logger().info('MoveGroup action server connected!')
        
        # ExecuteTrajectory action client for executing planned trajectories
        self.execute_trajectory_client = ActionClient(
            self, ExecuteTrajectory, '/execute_trajectory',
            callback_group=self.action_callback_group)
        self.get_logger().info('Waiting for ExecuteTrajectory action server...')
        self.execute_trajectory_client.wait_for_server()
        self.get_logger().info('ExecuteTrajectory action server connected!')
        
        # Motion planning service client
        self.plan_client = self.create_client(
            GetMotionPlan, '/plan_kinematic_path',
            callback_group=self.action_callback_group)
        self.get_logger().info('Waiting for motion planning service...')
        self.plan_client.wait_for_service()
        self.get_logger().info('Motion planning service connected!')
        
        # Joint names
        self.arm_joint_names = ['Joint1', 'Joint2', 'Joint3', 'Joint4', 'Joint5', 'Joint6']
        self.gripper_joint_names = ['Gripper']
        
        # TF2 for coordinate transformation
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # IK service client for computing joint positions from Cartesian pose
        self.ik_client = self.create_client(
            GetPositionIK, '/compute_ik',
            callback_group=self.action_callback_group)
        self.get_logger().info('Waiting for IK service...')
        self.ik_client.wait_for_service()
        self.get_logger().info('IK service connected!')
        
        # Cartesian path service (for short straight-line motions)
        self.cartesian_client = self.create_client(
            GetCartesianPath, '/compute_cartesian_path',
            callback_group=self.action_callback_group)
        self.get_logger().info('Waiting for Cartesian path service...')
        self.cartesian_client.wait_for_service()
        self.get_logger().info('Cartesian path service connected!')
        
        # Grasp offsets from config
        grasp_offsets = self.config.get('grasp_offsets', {})
        self.pre_grasp_z = grasp_offsets.get('pre_grasp_z', 0.05)
        self.grasp_z = grasp_offsets.get('grasp_z', 0.03)
        self.lift_z = grasp_offsets.get('lift_z', 0.05)
        
        # End effector orientation for top-down grasp (pointing down)
        # Quaternion from euler(0, pi, 0) - rotation 180 deg around Y axis
        # Add pi rotation around Z to align gripper properly
        # Note: Adjust Z rotation (last value) if gripper still rotates awkwardly
        grasp_rot = R.from_euler('xyz', [0, np.pi, np.pi])  # Y:180° + Z:180°
        quat = grasp_rot.as_quat()  # Returns [x, y, z, w]
        self.grasp_orientation = [quat[0], quat[1], quat[2], quat[3]]
        self.get_logger().info(f'Grasp orientation (xyzw): {self.grasp_orientation}')
        
        # Latest cube detections
        self.latest_cubes = {'green': [], 'blue': []}
        
        # Detection history for noise filtering (multi-frame confirmation)
        # Each entry: {'position': (x,y,z), 'count': int, 'last_seen': time}
        # Parameters are loaded from config in _load_positions()
        self.detection_history = {'green': [], 'blue': []}
        
        # Current joint state for IK seed
        self.current_joint_state = None
        self.sub_joint_state = self.create_subscription(
            JointState, '/joint_states', self._on_joint_state, 10,
            callback_group=self.subscription_callback_group)
        
        # Subscribe to cube detection topics (use separate callback group to receive msgs during workflow)
        self.sub_cubes_green = self.create_subscription(
            PoseArray, '/vision/cubes/green', self._on_cubes_green, 10,
            callback_group=self.subscription_callback_group)
        self.sub_cubes_blue = self.create_subscription(
            PoseArray, '/vision/cubes/blue', self._on_cubes_blue, 10,
            callback_group=self.subscription_callback_group)
        # Optional: subscribe to YOLO buttons info and a simple press command
        try:
            self.sub_buttons_info = self.create_subscription(
                String, self.buttons_info_topic, self._on_buttons_info, 10,
                callback_group=self.subscription_callback_group)
            self.sub_press_cmd = self.create_subscription(
                String, self.command_topic, self._on_press_cmd, 10,
                callback_group=self.subscription_callback_group)
            self.get_logger().info(f'Listening buttons_info: {self.buttons_info_topic}')
            self.get_logger().info(f'Listening press command: {self.command_topic}')
        except Exception:
            pass
        self.latest_buttons_by_label = {}
        self._armed = False
        self._request_deadline = None
        
        # State machine
        self.workflow_state = "idle"
        self.current_cube_color = None
        self.current_cube_position = None
        self._moving_now = False
        self._detection_start_time = None  # For non-blocking detection wait
        
        # Timer for workflow execution
        self.workflow_timer = self.create_timer(0.5, self._workflow_tick)
        
        # Print startup info
        self._print_startup_info()
    
    def _declare_parameters(self):
        """Declare ROS parameters"""
        self.declare_parameter('config_file', '')
        self.declare_parameter('auto_start', True)
        # Master switch for original sorting state machine (default True to preserve behavior)
        self.declare_parameter('enable_sorting', True)
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('camera_frame', 'camera_color_optical_frame')
        # Optional: Elevator press integration (does not affect original sorting FSM)
        self.declare_parameter('buttons_info_topic', '/vision/buttons_info')
        self.declare_parameter('command_topic', '/elevator/press_cmd')
        self.declare_parameter('press_button', '')
        self.declare_parameter('request_timeout_sec', 5.0)
        self.declare_parameter('approach_dist_m', 0.05)
        self.declare_parameter('press_depth_m', 0.008)
        self.declare_parameter('retreat_dist_m', 0.06)
        self.declare_parameter('contact_offset_dx', 0.0)
        self.declare_parameter('contact_offset_dy', 0.0)
        self.declare_parameter('contact_offset_dz', 0.0)
        self.declare_parameter('ee_press_axis', 'z')
        # Optional: end-effector orientation for pressing (Euler degrees: [roll, pitch, yaw])
        # Default faces -X (commonly used for pressing a vertical wall in front of robot)
        self.declare_parameter('ee_rpy_deg', [0.0, 180.0, 0.0])
        # Allow reaching the point without enforcing a specific orientation during pressing
        self.declare_parameter('press_free_orientation', True)
        # MoveIt/IK configuration
        self.declare_parameter('planning_group', 'Alicia')
        self.declare_parameter('ee_link', 'gripper_center')
        self.declare_parameter('ik_timeout_sec', 5.0)
        self.declare_parameter('ik_attempts', 8)
        # Position-only planning orientation bias (minimize wrist spin)
        self.declare_parameter('minimize_axial_rotation', True)
        # Prefer a specific "vertical click" orientation (ee_rpy_deg) during position-only planning.
        # This is a soft constraint (with tolerances). When enabled, it replaces the "keep current wrist" bias.
        self.declare_parameter('prefer_press_orientation', True)
        self.declare_parameter('orient_tol_deg_press_axis', 15.0)
        self.declare_parameter('orient_tol_deg_other_axes', 10.0)
        # Contact straight-line fallback along press axis
        self.declare_parameter('enable_contact_line_fallback', True)
        self.declare_parameter('contact_line_step_m', 0.010)
        self.declare_parameter('contact_line_max_m', 0.060)
        self.declare_parameter('contact_line_tolerance_m', 0.004)
    
    def _get_parameters(self):
        """Get parameter values"""
        self.config_file = self.get_parameter('config_file').value
        self.auto_start = self.get_parameter('auto_start').value
        self.enable_sorting = self.get_parameter('enable_sorting').value
        self.base_frame = self.get_parameter('base_frame').value
        self.camera_frame = self.get_parameter('camera_frame').value
        # Optional press integration params
        self.buttons_info_topic = self.get_parameter('buttons_info_topic').value
        self.command_topic = self.get_parameter('command_topic').value
        self.target_label = str(self.get_parameter('press_button').value or '').strip()
        self.request_timeout_sec = float(self.get_parameter('request_timeout_sec').value)
        self.approach_dist_m = float(self.get_parameter('approach_dist_m').value)
        self.press_depth_m = float(self.get_parameter('press_depth_m').value)
        self.retreat_dist_m = float(self.get_parameter('retreat_dist_m').value)
        self.contact_offset_dx = float(self.get_parameter('contact_offset_dx').value)
        self.contact_offset_dy = float(self.get_parameter('contact_offset_dy').value)
        self.contact_offset_dz = float(self.get_parameter('contact_offset_dz').value)
        self.ee_press_axis = str(self.get_parameter('ee_press_axis').value)
        # Parse press orientation (Euler degrees -> quaternion xyzw)
        try:
            rpy_list = list(self.get_parameter('ee_rpy_deg').value)
            if len(rpy_list) != 3:
                raise ValueError('ee_rpy_deg must be a list of 3 numbers [roll, pitch, yaw] in degrees')
            press_rot = R.from_euler('xyz', np.deg2rad(rpy_list))
            press_quat = press_rot.as_quat()
            self.press_orientation = [press_quat[0], press_quat[1], press_quat[2], press_quat[3]]
        except Exception as e:
            self.get_logger().warn(f'Failed to parse ee_rpy_deg, fallback to grasp orientation. Error: {e}')
            self.press_orientation = self.grasp_orientation
        # Press behavior
        self.press_free_orientation = bool(self.get_parameter('press_free_orientation').value)
        # MoveIt/IK configuration
        self.planning_group = str(self.get_parameter('planning_group').value)
        self.ee_link = str(self.get_parameter('ee_link').value)
        self.ik_timeout_sec = float(self.get_parameter('ik_timeout_sec').value)
        self.ik_attempts = int(self.get_parameter('ik_attempts').value)
        # Orientation bias params
        self.minimize_axial_rotation = bool(self.get_parameter('minimize_axial_rotation').value)
        self.prefer_press_orientation = bool(self.get_parameter('prefer_press_orientation').value)
        self.orient_tol_deg_press = float(self.get_parameter('orient_tol_deg_press_axis').value)
        self.orient_tol_deg_others = float(self.get_parameter('orient_tol_deg_other_axes').value)
        # Contact line fallback params
        self.enable_contact_line_fallback = bool(self.get_parameter('enable_contact_line_fallback').value)
        self.contact_line_step_m = float(self.get_parameter('contact_line_step_m').value)
        self.contact_line_max_m = float(self.get_parameter('contact_line_max_m').value)
        self.contact_line_tolerance_m = float(self.get_parameter('contact_line_tolerance_m').value)
    
    def _load_config(self):
        """Load configuration from YAML file"""
        config = {}
        
        if self.config_file and os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = yaml.safe_load(f) or {}
                self.get_logger().info(f'Loaded config from: {self.config_file}')
            except Exception as e:
                self.get_logger().warn(f'Failed to load config: {e}')
        else:
            # Try to find config in package share directory
            try:
                pkg_share = get_package_share_directory('alicia_d_cube_sort')
                default_config = os.path.join(pkg_share, 'config', 'cube_sorting.yaml')
                if os.path.exists(default_config):
                    with open(default_config, 'r') as f:
                        config = yaml.safe_load(f) or {}
                    self.get_logger().info(f'Loaded default config from: {default_config}')
            except Exception:
                pass
        
        return config
    
    def _load_positions(self):
        """Load robot positions from config"""
        positions = self.config.get('positions', {})
        
        # HOME position
        home = positions.get('home', {})
        self.home_position = home.get('joints', 
            [0.0, 0.1089, 0.6703, 0.0, -1.4174, 0.0])
        
        # Drop positions
        drop_green = positions.get('drop_green', {})
        self.drop_green_position = drop_green.get('joints',
            [1.0, -0.0483, 0.8309, -0.0545, -1.4830, -1.3617])
        
        drop_blue = positions.get('drop_blue', {})
        self.drop_blue_position = drop_blue.get('joints',
            [-1.0, 0.0882, 0.3399, 0.0468, -1.2804, -1.3249])
        
        # Color to drop position mapping
        self.color_drop_map = self.config.get('color_drop_map', {
            'green': 'drop_green',
            'blue': 'drop_blue'
        })
        
        # Gripper positions
        gripper = self.config.get('gripper', {})
        self.gripper_open = [gripper.get('open', 0.0)]
        self.gripper_closed = [gripper.get('closed', 0.024)]
        
        # Motion parameters
        motion = self.config.get('motion', {})
        self.arm_move_duration = motion.get('arm_move_duration', 2.0)
        self.gripper_duration = motion.get('gripper_duration', 1.0)
        self.detection_wait = motion.get('detection_wait', 2.0)
        
        # Detection confirmation parameters (noise filtering)
        detection_conf = self.config.get('detection_confirmation', {})
        self.detection_confirm_count = detection_conf.get('confirm_count', 5)
        self.detection_distance_threshold = detection_conf.get('distance_threshold', 0.01)
        self.detection_timeout = detection_conf.get('timeout', 2.0)
        
        # Grasp offsets
        grasp = self.config.get('grasp_offsets', {})
        self.pre_grasp_z = grasp.get('pre_grasp_z', 0.05)
        self.grasp_z = grasp.get('grasp_z', 0.01)
        self.lift_z = grasp.get('lift_z', 0.10)
        self.retract_distance = grasp.get('retract_distance', 0.05)  # Retract towards base while lifting
        
        # Sorting priority
        self.sorting_priority = self.config.get('sorting_priority', ['green', 'blue'])
    
    def _print_startup_info(self):
        """Print startup information"""
        self.get_logger().info('=' * 60)
        self.get_logger().info('Cube Sorting Node Started')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'Auto Start: {self.auto_start}')
        self.get_logger().info(f'Base Frame: {self.base_frame}')
        self.get_logger().info(f'Camera Frame: {self.camera_frame}')
        self.get_logger().info('-' * 60)
        self.get_logger().info('Positions:')
        self.get_logger().info(f'  HOME: {self.home_position}')
        self.get_logger().info(f'  DROP_GREEN: {self.drop_green_position}')
        self.get_logger().info(f'  DROP_BLUE: {self.drop_blue_position}')
        self.get_logger().info('-' * 60)
        self.get_logger().info('Color Drop Mapping:')
        for color, drop_name in self.color_drop_map.items():
            self.get_logger().info(f'  {color} -> {drop_name}')
        self.get_logger().info('-' * 60)
        self.get_logger().info('Sorting Priority: ' + ' -> '.join(self.sorting_priority))
        self.get_logger().info('=' * 60)
        
        if self.auto_start:
            self.get_logger().info('Auto-starting workflow in 1 seconds...')
            time.sleep(1)
            self.workflow_state = "idle"
            # Sorting FSM remains as-is; press flow is command-triggered only.

    def _on_buttons_info(self, msg: String):
        """Cache latest base-frame positions by label from /vision/buttons_info JSON."""
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        dets = data.get('detections', []) or []
        for d in dets:
            label = str(d.get('cls', '')).strip()
            base_pose = d.get('base_pose', {}) or {}
            self.latest_buttons_by_label[label] = (
                float(base_pose.get('x', 0.0)),
                float(base_pose.get('y', 0.0)),
                float(base_pose.get('z', 0.0)),
            )
        # If armed and target available, execute immediately; else watch for timeout
        if self._armed:
            lbl = self.target_label
            if lbl and lbl in self.latest_buttons_by_label:
                self._execute_press_cycle(self.latest_buttons_by_label[lbl])
                self._armed = False
                self._request_deadline = None
            elif self._request_deadline is not None and time.time() > self._request_deadline:
                self.get_logger().warn(f'Press request timeout for target "{self.target_label}"')
                self._armed = False
                self._request_deadline = None

    def _on_press_cmd(self, msg: String):
        """Arm one-shot press; msg.data is the button label (e.g., '3')."""
        label = str(msg.data).strip()
        if not label:
            self.get_logger().warn('Empty press command; ignore.')
            return
        self.target_label = label
        self._armed = True
        self._request_deadline = time.time() + max(0.0, self.request_timeout_sec) if self.request_timeout_sec > 0 else None
        self.get_logger().info(f'Armed press for label="{self.target_label}"')
        # If already cached, execute at once
        if label in self.latest_buttons_by_label:
            self._execute_press_cycle(self.latest_buttons_by_label[label])
            self._armed = False
            self._request_deadline = None

    def _axis_offset(self, x, y, z, dist):
        """Offset along configured ee_press_axis in base frame."""
        axis = self.ee_press_axis.strip().lower()
        sign = -1.0 if axis.startswith('-') else 1.0
        a = axis[1:] if axis.startswith('-') else axis
        if a == 'x':
            return (x + sign * dist, y, z)
        if a == 'y':
            return (x, y + sign * dist, z)
        return (x, y, z + sign * dist)

    def _press_dir_base(self, orientation_quat_xyzw):
        """
        Compute press direction unit vector in base frame given the configured ee_press_axis
        and the provided end-effector orientation (quaternion xyzw).
        The axis is taken in EEF frame then rotated by the orientation into base frame.
        """
        axis = self.ee_press_axis.strip().lower()
        sign = -1.0 if axis.startswith('-') else 1.0
        a = axis[1:] if axis.startswith('-') else axis
        # If we allow free orientation, interpret ee_press_axis directly in base frame
        # to avoid double-inversion confusion from the current EEF orientation.
        if getattr(self, 'press_free_orientation', False):
            if a == 'x':
                v_base = np.array([1.0, 0.0, 0.0]) * sign
            elif a == 'y':
                v_base = np.array([0.0, 1.0, 0.0]) * sign
            else:
                v_base = np.array([0.0, 0.0, 1.0]) * sign
            return v_base
        # Otherwise, take axis in EEF frame and rotate by the specified orientation
        if a == 'x':
            v_eef = np.array([1.0, 0.0, 0.0])
        elif a == 'y':
            v_eef = np.array([0.0, 1.0, 0.0])
        else:
            v_eef = np.array([0.0, 0.0, 1.0])
        q = orientation_quat_xyzw  # [x,y,z,w]
        rot = R.from_quat([q[0], q[1], q[2], q[3]])
        v_base = rot.apply(v_eef) * sign
        n = np.linalg.norm(v_base)
        return (v_base / n) if n > 1e-9 else v_base
    
    def _lookup_ee_quat(self):
        """查询当前末端在 base_frame 下的四元数 [x,y,z,w]，失败则返回单位四元数。"""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_link,
                rclpy.time.Time(), timeout=Duration(seconds=0.2))
            r = tf.transform.rotation
            return [r.x, r.y, r.z, r.w]
        except Exception:
            return [0.0, 0.0, 0.0, 1.0]
    
    def _lookup_ee_position(self):
        """查询当前末端在 base_frame 下的位置 (x,y,z)，失败返回 None。"""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_link,
                rclpy.time.Time(), timeout=Duration(seconds=0.2))
            t = tf.transform.translation
            return (float(t.x), float(t.y), float(t.z))
        except Exception:
            return None

    def _quat_align_axis_to_vec(self, axis_char, vec_base, roll_deg=0.0):
        """
        构造四元数，使得末端某坐标轴与给定基坐标方向对齐，并在该轴上再施加一个滚转角。
        - axis_char: 'x' | 'y' | 'z' （指 EEF 中哪根轴需要对齐）
        - vec_base:  目标方向（基坐标系）
        - roll_deg:  围绕该轴的滚转角（度）
        返回: [x,y,z,w]
        """
        v = np.array(vec_base, dtype=float)
        n = np.linalg.norm(v)
        if n < 1e-9:
            # 退化时给单位四元数
            return [0.0, 0.0, 0.0, 1.0]
        v = v / n
        # 选择一个与 v 不共线的“上方向”提示
        up_hint = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(up_hint, v)) > 0.95:
            up_hint = np.array([0.0, 1.0, 0.0])
        # 以 v 为主要轴，构建右手正交基
        side = np.cross(v, up_hint)
        side = side / (np.linalg.norm(side) + 1e-12)
        up = np.cross(side, v)
        up = up / (np.linalg.norm(up) + 1e-12)
        # 将该正交基映射到 EEF 坐标系的指定轴
        # 期望：EEF +X 对齐 v，+Y 对齐 up，+Z 对齐 side（或根据 axis_char 置换）
        if axis_char == 'x':
            R_base = np.stack([v, up, side], axis=1)  # 列向量为 X,Y,Z 轴
        elif axis_char == 'y':
            R_base = np.stack([side, v, up], axis=1)
        else:  # 'z'
            R_base = np.stack([up, side, v], axis=1)
        # 围绕对齐轴增加滚转
        roll_rad = np.deg2rad(roll_deg)
        if abs(roll_rad) > 1e-9:
            if axis_char == 'x':
                R_roll = R.from_euler('x', roll_rad).as_matrix()
            elif axis_char == 'y':
                R_roll = R.from_euler('y', roll_rad).as_matrix()
            else:
                R_roll = R.from_euler('z', roll_rad).as_matrix()
            R_base = R_base @ R_roll
        q = R.from_matrix(R_base).as_quat()
        return [q[0], q[1], q[2], q[3]]
    
    def _candidate_orientations_for_free(self):
        """
        Candidate orientations to try when orientation is not enforced.
        Includes configured press orientation and several simple wrist rotations.
        """
        q_list = []
        # 0) 基于按压轴的“自动指向”姿态（无需手动输入姿态）
        try:
            dir_base = self._press_dir_base(self.press_orientation)
            main_axis = self.ee_press_axis.strip().lower()
            main_axis = main_axis[1:] if main_axis.startswith('-') else main_axis
            for roll in [0.0, 45.0, -45.0, 90.0, -90.0]:
                q_auto = self._quat_align_axis_to_vec(main_axis if main_axis in ['x','y','z'] else 'x',
                                                      dir_base, roll_deg=roll)
                q_list.append(q_auto)
        except Exception:
            pass
        # 1) 配置的按压姿态优先（作为备选）
        q_list.append(self.press_orientation)
        # 2) 标准基准姿态
        q_list.append([0.0, 0.0, 0.0, 1.0])
        # 3) 粗网格搜索：yaw ∈ {0, ±90, 180}，pitch ∈ {0, 90, 180}，roll ∈ {0, ±90}
        yaw_set = [0.0, 90.0, -90.0, 180.0]
        pitch_set = [0.0, 90.0, 180.0]
        roll_set = [0.0, 90.0, -90.0]
        for yaw_deg in yaw_set:
            for pitch_deg in pitch_set:
                for roll_deg in roll_set:
                    rot = R.from_euler('zyx', [np.deg2rad(yaw_deg), np.deg2rad(pitch_deg), np.deg2rad(roll_deg)])
                    q = rot.as_quat()
                    q_list.append([q[0], q[1], q[2], q[3]])
        # Deduplicate
        uniq = []
        for q in q_list:
            if not any(np.allclose(q, u, atol=1e-3) for u in uniq):
                uniq.append(q)
        return uniq

    def _execute_press_cycle(self, target_pos):
        """approach -> contact -> (optional press-in) -> retreat -> back-to-start"""
        if self._moving_now:
            self.get_logger().warn('Busy; ignore press command.')
            return

        # 记录按压开始时的关节姿态，方便结束后回到“初始姿态”而不是固定 HOME
        start_joints = None
        if self.current_joint_state is not None:
            joints = []
            for joint_name in self.arm_joint_names:
                if joint_name in self.current_joint_state.name:
                    idx = self.current_joint_state.name.index(joint_name)
                    joints.append(self.current_joint_state.position[idx])
                else:
                    # 如果有任一关节在当前状态中缺失，就放弃“回到初始姿态”的逻辑，退回 HOME
                    self.get_logger().warn(f'Start pose capture: joint {joint_name} not found; will fall back to HOME at the end')
                    joints = []
                    break
            if joints:
                start_joints = joints
        x = target_pos[0] + self.contact_offset_dx
        y = target_pos[1] + self.contact_offset_dy
        z = target_pos[2] + self.contact_offset_dz
        contact = (x, y, z)
        # Offset along the end-effector press axis expressed in base frame
        dir_base = self._press_dir_base(self.press_orientation)  # unit vector
        approach = (contact[0] - dir_base[0] * self.approach_dist_m,
                    contact[1] - dir_base[1] * self.approach_dist_m,
                    contact[2] - dir_base[2] * self.approach_dist_m)
        press_in = (contact[0] + dir_base[0] * self.press_depth_m,
                    contact[1] + dir_base[1] * self.press_depth_m,
                    contact[2] + dir_base[2] * self.press_depth_m)
        retreat = (contact[0] - dir_base[0] * self.retreat_dist_m,
                   contact[1] - dir_base[1] * self.retreat_dist_m,
                   contact[2] - dir_base[2] * self.retreat_dist_m)
        skip_contact = self.press_depth_m <= 1e-6

        self._moving_now = True
        try:
            self.get_logger().info(f'Press cycle target=({x:.3f},{y:.3f},{z:.3f}) axis={self.ee_press_axis} '
                                   f'[{self.approach_dist_m:.3f},{self.press_depth_m:.3f},{self.retreat_dist_m:.3f}] m')
            if skip_contact:
                self.get_logger().info('press_depth_m <= 0: skip contact/press-in; run approach-retreat-only cycle')
            self.get_logger().info(f'Press dir base=({dir_base[0]:.3f},{dir_base[1]:.3f},{dir_base[2]:.3f}); '
                                   f'approach=({approach[0]:.3f},{approach[1]:.3f},{approach[2]:.3f}), '
                                   f'contact=({contact[0]:.3f},{contact[1]:.3f},{contact[2]:.3f}), '
                                   f'press_in=({press_in[0]:.3f},{press_in[1]:.3f},{press_in[2]:.3f}), '
                                   f'retreat=({retreat[0]:.3f},{retreat[1]:.3f},{retreat[2]:.3f})')
            if self.press_free_orientation:
                # 使用位置仅约束规划，速度快且不需要显式姿态
                if not self.move_to_position_only_with_retry(approach, tol_primary=0.010, tol_fallback=0.015, planning_time_primary=4.0):
                    self.get_logger().error('Approach failed (position-only)')
                    return
                if not skip_contact:
                    if not self.move_to_position_only_with_retry(contact, tol_primary=0.008, tol_fallback=0.012, planning_time_primary=3.0):
                        self.get_logger().warn('Contact failed (position-only); trying axis-aligned line fallback...')
                        if not self._line_fallback_to_contact(contact, dir_base):
                            self.get_logger().warn('Contact failed (line fallback); trying Cartesian path to contact...')
                            if not self._cartesian_path_to(contact, eef_step=0.005, jump_threshold=0.0, max_attempt_sec=3.0):
                                self.get_logger().warn('Contact failed (cartesian); trying final free-IK-to-contact...')
                                if not self._final_contact_free_ik(contact):
                                    self.get_logger().error('Contact failed (final IK)')
                                    return
                    if not self.move_to_position_only_with_retry(press_in, tol_primary=0.008, tol_fallback=0.012, planning_time_primary=3.0):
                        self.get_logger().warn('Press-in failed (position-only); trying Cartesian path...')
                        if not self._cartesian_path_to(press_in, eef_step=0.005, jump_threshold=0.0, max_attempt_sec=3.0):
                            self.get_logger().error('Press-in failed (cartesian)')
                            return
                    if not self.move_to_position_only_with_retry(contact, tol_primary=0.008, tol_fallback=0.012, planning_time_primary=3.0):
                        self.get_logger().error('Back to contact failed (position-only)')
                        return
                if not self.move_to_position_only_with_retry(retreat, tol_primary=0.010, tol_fallback=0.015, planning_time_primary=4.0):
                    self.get_logger().warn('Retreat failed (position-only); continue to HOME')
            else:
                if not self.move_to_pose(approach, orientation=self.press_orientation):
                    self.get_logger().error('Approach failed')
                    return
                if not skip_contact:
                    if not self.move_to_pose(contact, orientation=self.press_orientation, duration_sec=1.0):
                        self.get_logger().error('Contact failed')
                        return
                    if not self.move_to_pose(press_in, orientation=self.press_orientation, duration_sec=0.8):
                        self.get_logger().error('Press-in failed')
                        return
                    if not self.move_to_pose(contact, orientation=self.press_orientation, duration_sec=0.8):
                        self.get_logger().error('Back to contact failed')
                        return
                if not self.move_to_pose(retreat, orientation=self.press_orientation):
                    self.get_logger().warn('Retreat failed; continue to HOME')
            # 按压结束后优先回到按压开始时的姿态；若捕获失败则退回 HOME
            if start_joints is not None:
                self.get_logger().info('Returning to press-start joint pose instead of HOME')
                if not self.move_arm_to_joint_positions(start_joints, 3.0):
                    self.get_logger().warn('Failed to return to press-start pose; falling back to HOME')
                    self.move_to_home()
            else:
                self.move_to_home()
            self.get_logger().info('Press cycle completed')
        finally:
            self._moving_now = False
    
    def _on_cubes_green(self, msg: PoseArray):
        """Callback for green cube detections (positions already in base frame)"""
        detections = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        self.latest_cubes['green'] = detections
        self._update_detection_history('green', detections)
    
    def _on_cubes_blue(self, msg: PoseArray):
        """Callback for blue cube detections (positions already in base frame)"""
        detections = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        self.latest_cubes['blue'] = detections
        self._update_detection_history('blue', detections)
    
    def _update_detection_history(self, color, detections):
        """Update detection history for multi-frame confirmation"""
        current_time = time.time()
        history = self.detection_history[color]
        
        # Remove old entries that haven't been seen recently
        history[:] = [h for h in history 
                      if current_time - h['last_seen'] < self.detection_timeout]
        
        # Match current detections to history
        for det in detections:
            matched = False
            for h in history:
                dist = np.sqrt(
                    (det[0] - h['position'][0])**2 +
                    (det[1] - h['position'][1])**2 +
                    (det[2] - h['position'][2])**2
                )
                if dist < self.detection_distance_threshold:
                    # Update existing entry with averaged position
                    alpha = 0.3  # Smoothing factor
                    h['position'] = (
                        h['position'][0] * (1-alpha) + det[0] * alpha,
                        h['position'][1] * (1-alpha) + det[1] * alpha,
                        h['position'][2] * (1-alpha) + det[2] * alpha
                    )
                    h['count'] += 1
                    h['last_seen'] = current_time
                    matched = True
                    break
            
            if not matched:
                # New detection, add to history
                history.append({
                    'position': det,
                    'count': 1,
                    'last_seen': current_time
                })
    
    def _get_confirmed_cubes(self, color):
        """Get cubes that have been confirmed by multiple detections"""
        confirmed = []
        for h in self.detection_history[color]:
            if h['count'] >= self.detection_confirm_count:
                confirmed.append(h['position'])
        return confirmed
    
    def _on_joint_state(self, msg: JointState):
        """Callback for joint state updates"""
        self.current_joint_state = msg
    
    def _transform_to_base(self, position_camera):
        """Transform position from camera frame to base frame"""
        try:
            # Get transform from camera to base
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, self.camera_frame,
                rclpy.time.Time(), timeout=Duration(seconds=1.0))
            
            # Apply transformation
            t = transform.transform.translation
            r = transform.transform.rotation
            
            # Convert quaternion to rotation matrix
            rot = R.from_quat([r.x, r.y, r.z, r.w])
            
            # Transform point
            p_camera = np.array(position_camera)
            p_base = rot.apply(p_camera) + np.array([t.x, t.y, t.z])
            
            return tuple(p_base)
            
        except TransformException as e:
            self.get_logger().warn(f'TF transform failed: {e}')
            return None
    
    def compute_ik(self, position, orientation=None):
        """
        Compute inverse kinematics for a target pose.
        
        Args:
            position: (x, y, z) tuple in base frame
            orientation: (qx, qy, qz, qw) quaternion, defaults to top-down grasp
            
        Returns:
            List of joint positions or None if IK failed
        """
        if orientation is None:
            orientation = self.grasp_orientation
        
        self.get_logger().info(f'Computing IK for position: ({position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f})')
        self.get_logger().info(f'Orientation (xyzw): ({orientation[0]:.4f}, {orientation[1]:.4f}, {orientation[2]:.4f}, {orientation[3]:.4f})')
        
        # Build IK request
        request = GetPositionIK.Request()
        request.ik_request.group_name = self.planning_group
        request.ik_request.avoid_collisions = False  # Disable collision check for faster IK
        # Timeout and attempts
        whole = int(self.ik_timeout_sec)
        frac = self.ik_timeout_sec - whole
        request.ik_request.timeout.sec = max(0, whole)
        request.ik_request.timeout.nanosec = int(max(0.0, frac) * 1e9)
        try:
            request.ik_request.attempts = max(1, self.ik_attempts)
        except Exception:
            pass
        
        # Set the end effector link name
        request.ik_request.ik_link_name = self.ee_link
        
        # Use current joint state as seed for IK solver
        if self.current_joint_state is not None:
            request.ik_request.robot_state.joint_state = self.current_joint_state
        
        # Set target pose
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = self.base_frame
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose.position.x = float(position[0])
        pose_stamped.pose.position.y = float(position[1])
        pose_stamped.pose.position.z = float(position[2])
        pose_stamped.pose.orientation.x = float(orientation[0])
        pose_stamped.pose.orientation.y = float(orientation[1])
        pose_stamped.pose.orientation.z = float(orientation[2])
        pose_stamped.pose.orientation.w = float(orientation[3])
        request.ik_request.pose_stamped = pose_stamped
        
        # Call IK service
        try:
            future = self.ik_client.call_async(request)
            
            # Wait for result with timeout
            timeout_sec = 5.0
            start_time = time.time()
            while not future.done():
                if time.time() - start_time > timeout_sec:
                    self.get_logger().error('IK service call timeout')
                    return None
                time.sleep(0.05)
            
            response = future.result()
            
            if response.error_code.val == response.error_code.SUCCESS:
                # Extract joint positions for arm joints
                joint_positions = []
                for joint_name in self.arm_joint_names:
                    if joint_name in response.solution.joint_state.name:
                        idx = response.solution.joint_state.name.index(joint_name)
                        joint_positions.append(response.solution.joint_state.position[idx])
                
                if len(joint_positions) == len(self.arm_joint_names):
                    self.get_logger().info(f'IK solution found: {[f"{j:.3f}" for j in joint_positions]}')
                    return joint_positions
                else:
                    self.get_logger().error('IK solution incomplete')
                    return None
            else:
                # More detailed error message
                error_codes = {
                    -1: "PLANNING_FAILED",
                    -2: "INVALID_MOTION_PLAN",
                    -3: "MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE",
                    -4: "CONTROL_FAILED",
                    -5: "UNABLE_TO_AQUIRE_SENSOR_DATA",
                    -6: "TIMED_OUT",
                    -7: "PREEMPTED",
                    -10: "START_STATE_IN_COLLISION",
                    -11: "START_STATE_VIOLATES_PATH_CONSTRAINTS",
                    -12: "GOAL_IN_COLLISION",
                    -13: "GOAL_VIOLATES_PATH_CONSTRAINTS",
                    -14: "GOAL_CONSTRAINTS_VIOLATED",
                    -15: "INVALID_GROUP_NAME",
                    -16: "INVALID_GOAL_CONSTRAINTS",
                    -17: "INVALID_ROBOT_STATE",
                    -18: "INVALID_LINK_NAME",
                    -19: "INVALID_OBJECT_NAME",
                    -31: "NO_IK_SOLUTION",
                    99999: "FAILURE",
                }
                error_name = error_codes.get(response.error_code.val, "UNKNOWN")
                self.get_logger().warn(f'IK failed with error code: {response.error_code.val} ({error_name})')
                self.get_logger().warn(f'  Target position: ({position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f})')
                return None
                
        except Exception as e:
            self.get_logger().error(f'IK service call failed: {e}')
            return None
    
    def move_to_pose(self, position, orientation=None, duration_sec=None):
        """
        Move arm to a Cartesian pose using IK.
        
        Args:
            position: (x, y, z) tuple in base frame
            orientation: (qx, qy, qz, qw) quaternion
            duration_sec: Motion duration
            
        Returns:
            True if successful, False otherwise
        """
        joint_positions = self.compute_ik(position, orientation)
        if joint_positions is None:
            return False
        
        return self.move_arm_to_joint_positions(joint_positions, duration_sec)
    
    def move_to_pose_free(self, position, duration_sec=None):
        """
        Move to a Cartesian position allowing free orientation by trying
        several candidate orientations and using the first IK that succeeds.
        """
        idx = 0
        for q in self._candidate_orientations_for_free():
            idx += 1
            joint_positions = self.compute_ik(position, q)
            if joint_positions is not None:
                self.get_logger().info(f'Free-ori IK succeeded with candidate #{idx}')
                return self.move_arm_to_joint_positions(joint_positions, duration_sec)
        self.get_logger().error('Free-ori IK failed for all candidates')
        return False
    
    def pick_cube(self, cube_position):
        """
        Execute pick operation for a cube at the given position.
        
        Args:
            cube_position: (x, y, z) tuple in base frame
            
        Returns:
            True if successful, False otherwise
        """
        x, y, z = cube_position
        
        # Step 1: Move to pre-grasp position (above the cube)
        pre_grasp_pos = (x, y, z + self.pre_grasp_z)
        self.get_logger().info(f'Moving to pre-grasp: {pre_grasp_pos}')
        if not self.move_to_pose(pre_grasp_pos):
            self.get_logger().error('Failed to reach pre-grasp position')
            return False
        time.sleep(0.5)  # Wait for arm to settle
        
        # Step 2: Open gripper (arm is now at pre-grasp)
        if not self.open_gripper():
            self.get_logger().warn('Gripper open command may have failed')
        time.sleep(0.5)  # Wait for gripper to fully open
        
        # Step 3: Move down to grasp position
        grasp_pos = (x, y, z + self.grasp_z)
        self.get_logger().info(f'Moving to grasp: {grasp_pos}')
        if not self.move_to_pose(grasp_pos, duration_sec=1.5):
            self.get_logger().error('Failed to reach grasp position')
            return False
        time.sleep(0.5)  # Wait for arm to fully settle before grasping
        
        # Step 4: Close gripper to grasp cube (arm is now at grasp position)
        self.get_logger().info('Closing gripper to grasp cube...')
        if not self.close_gripper():
            self.get_logger().warn('Gripper close command may have failed')
        time.sleep(1.0)  # Wait longer for gripper to fully close and grip cube
        
        # Step 5: Retract and lift the cube (reduce moment arm on Joint 2)
        # Calculate retract direction (towards base origin to reduce horizontal distance)
        horizontal_dist = np.sqrt(x**2 + y**2)
        if horizontal_dist > 0.01:  # Avoid division by zero
            # Retract vector: move towards base origin
            retract_x = -x / horizontal_dist * self.retract_distance
            retract_y = -y / horizontal_dist * self.retract_distance
        else:
            retract_x = 0.0
            retract_y = 0.0
        
        lift_pos = (x + retract_x, y + retract_y, z + self.lift_z)
        self.get_logger().info(f'Retract & lift to: {lift_pos} (retracted {self.retract_distance:.3f}m towards base)')
        if not self.move_to_pose(lift_pos, duration_sec=1.5):
            self.get_logger().error('Failed to retract and lift cube')
            return False
        
        self.get_logger().info('Cube picked successfully!')
        return True

    def plan_to_joint_positions(self, joint_positions):
        """
        Plan a trajectory to the specified joint positions using MoveIt motion planning.
        
        Args:
            joint_positions: List of target joint positions
            
        Returns:
            Planned trajectory or None if planning failed
        """
        request = GetMotionPlan.Request()
        
        # Set group name
        request.motion_plan_request.group_name = "Alicia"
        
        # Set number of planning attempts and allowed time
        request.motion_plan_request.num_planning_attempts = 5
        request.motion_plan_request.allowed_planning_time = 5.0
        
        # Set velocity and acceleration scaling
        request.motion_plan_request.max_velocity_scaling_factor = 0.3
        request.motion_plan_request.max_acceleration_scaling_factor = 0.3
        
        # Use current state as start state
        request.motion_plan_request.start_state.is_diff = True
        
        # Set goal constraints (joint space)
        goal_constraints = Constraints()
        goal_constraints.name = "joint_goal"
        
        for i, joint_name in enumerate(self.arm_joint_names):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = joint_name
            joint_constraint.position = float(joint_positions[i])
            joint_constraint.tolerance_above = 0.01  # ~0.5 degrees
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 1.0
            goal_constraints.joint_constraints.append(joint_constraint)
        
        request.motion_plan_request.goal_constraints.append(goal_constraints)
        
        # Call planning service
        try:
            self.get_logger().info(f'Planning to joint positions: {[f"{j:.3f}" for j in joint_positions]}')
            future = self.plan_client.call_async(request)
            
            # Wait for result with timeout
            timeout_sec = 10.0
            start_time = time.time()
            while not future.done():
                if time.time() - start_time > timeout_sec:
                    self.get_logger().error('Motion planning service timeout')
                    return None
                time.sleep(0.05)
            
            response = future.result()
            
            if response.motion_plan_response.error_code.val == 1:  # SUCCESS
                self.get_logger().info(f'Motion planning succeeded, trajectory has {len(response.motion_plan_response.trajectory.joint_trajectory.points)} points')
                return response.motion_plan_response.trajectory
            else:
                error_codes = {
                    1: "SUCCESS",
                    -1: "PLANNING_FAILED",
                    -2: "INVALID_MOTION_PLAN",
                    -4: "CONTROL_FAILED",
                    -6: "TIMED_OUT",
                    -10: "START_STATE_IN_COLLISION",
                    -12: "GOAL_IN_COLLISION",
                    -15: "INVALID_GROUP_NAME",
                    -31: "NO_IK_SOLUTION",
                    99999: "FAILURE",
                }
                error_name = error_codes.get(response.motion_plan_response.error_code.val, "UNKNOWN")
                self.get_logger().error(f'Motion planning failed: {response.motion_plan_response.error_code.val} ({error_name})')
                return None
                
        except Exception as e:
            self.get_logger().error(f'Motion planning service call failed: {e}')
            return None
    
    def plan_to_position_only(self, position, tolerance=0.01, planning_time=5.0, attempts=3, vel_scale=0.3, acc_scale=0.3):
        """
        仅约束末端位置（不约束姿态）进行规划，让 MoveIt 自动选择可达姿态。
        """
        request = GetMotionPlan.Request()
        req = request.motion_plan_request
        req.group_name = self.planning_group
        req.num_planning_attempts = int(max(1, attempts))
        req.allowed_planning_time = float(max(0.5, planning_time))
        req.max_velocity_scaling_factor = float(max(0.0, min(1.0, vel_scale)))
        req.max_acceleration_scaling_factor = float(max(0.0, min(1.0, acc_scale)))
        # 明确指定起始状态为当前关节状态，减少执行端“起跳”导致的控制失败
        req.start_state.is_diff = False
        if self.current_joint_state is not None:
            req.start_state.joint_state = self.current_joint_state
        else:
            req.start_state.is_diff = True
        
        # 位置约束：以目标点为中心的球形容差区
        pc = PositionConstraint()
        pc.header.frame_id = self.base_frame
        pc.link_name = self.ee_link
        pc.weight = 1.0
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [float(max(1e-3, tolerance))]  # 半径
        sphere_pose = Pose()
        sphere_pose.position.x = float(position[0])
        sphere_pose.position.y = float(position[1])
        sphere_pose.position.z = float(position[2])
        sphere_pose.orientation.w = 1.0
        pc.constraint_region.primitives.append(sphere)
        pc.constraint_region.primitive_poses.append(sphere_pose)
        goal = Constraints()
        goal.position_constraints.append(pc)
        
        # 姿态偏好（软约束）：
        # - prefer_press_orientation=True: 尽量贴近 ee_rpy_deg 对应的 press_orientation（更像“垂直点击”）
        # - 否则 minimize_axial_rotation=True: 尽量贴近当前末端姿态（减少无用自旋）
        q_pref = None
        if getattr(self, 'prefer_press_orientation', False):
            q_pref = self.press_orientation
        elif self.minimize_axial_rotation:
            q_now = self._lookup_ee_quat()
            q_pref = q_now
        if q_pref is not None:
            oc = OrientationConstraint()
            oc.header.frame_id = self.base_frame
            oc.link_name = self.ee_link
            oc.orientation.x = float(q_pref[0])
            oc.orientation.y = float(q_pref[1])
            oc.orientation.z = float(q_pref[2])
            oc.orientation.w = float(q_pref[3])
            # 将“按压轴”作为主要轴，给出略宽的容差；其他轴更紧一些
            axis = self.ee_press_axis.strip().lower()
            a = axis[1:] if axis.startswith('-') else axis
            tol_press = float(max(1.0, self.orient_tol_deg_press)) * np.pi / 180.0
            tol_other = float(max(1.0, self.orient_tol_deg_others)) * np.pi / 180.0
            if a == 'x':
                oc.absolute_x_axis_tolerance = tol_press
                oc.absolute_y_axis_tolerance = tol_other
                oc.absolute_z_axis_tolerance = tol_other
            elif a == 'y':
                oc.absolute_x_axis_tolerance = tol_other
                oc.absolute_y_axis_tolerance = tol_press
                oc.absolute_z_axis_tolerance = tol_other
            else:
                oc.absolute_x_axis_tolerance = tol_other
                oc.absolute_y_axis_tolerance = tol_other
                oc.absolute_z_axis_tolerance = tol_press
            oc.weight = 0.7 if getattr(self, 'prefer_press_orientation', False) else 0.5
            # 将该约束作为路径约束加入（对整条轨迹生效）
            req.path_constraints.orientation_constraints.append(oc)
        
        req.goal_constraints.append(goal)
        
        try:
            self.get_logger().info(f'Planning (position-only) to: ({position[0]:.3f},{position[1]:.3f},{position[2]:.3f}) tol={tolerance:.3f} m')
            future = self.plan_client.call_async(request)
            timeout_sec = planning_time + 5.0
            start_time = time.time()
            while not future.done():
                if time.time() - start_time > timeout_sec:
                    self.get_logger().error('Motion planning (position-only) timeout')
                    return None
                time.sleep(0.05)
            response = future.result()
            if response.motion_plan_response.error_code.val == 1:
                traj = response.motion_plan_response.trajectory
                self.get_logger().info(f'Planning (position-only) OK, points={len(traj.joint_trajectory.points)}')
                return traj
            self.get_logger().error(f'Planning (position-only) failed: code={response.motion_plan_response.error_code.val}')
            return None
        except Exception as e:
            self.get_logger().error(f'Planning (position-only) call failed: {e}')
            return None
    
    def move_to_position_only(self, position, tolerance=0.01, planning_time=5.0, vel_scale=0.3, acc_scale=0.3, attempts=3):
        traj = self.plan_to_position_only(
            position,
            tolerance=tolerance,
            planning_time=planning_time,
            attempts=attempts,
            vel_scale=vel_scale,
            acc_scale=acc_scale,
        )
        if traj is None:
            return False
        return self.execute_trajectory(traj)
    
    def move_to_position_only_with_retry(self, position, tol_primary, tol_fallback, planning_time_primary=4.0):
        """
        先用更紧的容差和较快速度规划，失败则放宽容差并降低速度快速重试一次。
        """
        if self.move_to_position_only(position, tolerance=tol_primary, planning_time=planning_time_primary, vel_scale=0.25, acc_scale=0.25, attempts=3):
            return True
        self.get_logger().warn(f'Position-only execute failed, retry with tol={tol_fallback:.3f} and slower speed')
        return self.move_to_position_only(position, tolerance=tol_fallback, planning_time=planning_time_primary+2.0, vel_scale=0.15, acc_scale=0.15, attempts=4)
    
    def _line_fallback_to_contact(self, contact_pos, dir_base):
        """
        兜底：沿按压轴方向，用小步长做直线插补前进到 contact 附近。
        仅用于常规划失败时的短距离直进；不做避障。
        """
        if not self.enable_contact_line_fallback:
            return False
        step = max(0.002, min(0.05, self.contact_line_step_m))
        max_len = max(0.01, min(0.20, self.contact_line_max_m))
        tol = max(0.001, min(0.02, self.contact_line_tolerance_m))
        remaining = max_len
        for _ in range(int(np.ceil(max_len / step)) + 1):
            cur = self._lookup_ee_position()
            if cur is None:
                self.get_logger().warn('EE position unavailable; abort line fallback')
                return False
            # 计算沿按压轴的剩余距离（投影）
            vec = np.array([contact_pos[0] - cur[0], contact_pos[1] - cur[1], contact_pos[2] - cur[2]])
            proj = float(np.dot(vec, np.array(dir_base)))
            if abs(proj) <= tol:
                return True  # 已足够接近
            move_len = float(np.sign(proj)) * min(abs(proj), step, remaining)
            next_pos = (cur[0] + dir_base[0] * move_len,
                        cur[1] + dir_base[1] * move_len,
                        cur[2] + dir_base[2] * move_len)
            if not self.move_to_position_only_with_retry(next_pos, tol_primary=0.010, tol_fallback=0.015, planning_time_primary=2.5):
                return False
            remaining -= abs(move_len)
        # 最后再检查一次
        cur = self._lookup_ee_position()
        if cur is None:
            return False
        vec = np.array([contact_pos[0] - cur[0], contact_pos[1] - cur[1], contact_pos[2] - cur[2]])
        proj = float(np.dot(vec, np.array(dir_base)))
        return abs(proj) <= tol
    
    def _final_contact_free_ik(self, contact_pos):
        """
        最终兜底：对 contact 位置做自由姿态 IK，成功则以关节空间规划执行。
        """
        joints = None
        # 尝试少量候选姿态，避免过慢
        for q in self._candidate_orientations_for_free()[:8]:
            joints = self.compute_ik(contact_pos, q)
            if joints is not None:
                break
        if joints is None:
            return False
        # 用关节目标规划+执行（比直接 FollowJointTrajectory 更稳）
        return self.move_arm_with_moveit(joints)
    
    def _cartesian_path_to(self, target_pos, eef_step=0.005, jump_threshold=0.0, max_attempt_sec=3.0):
        """
        使用 MoveIt 笛卡尔路径服务，从当前末端位姿到 target_pos 生成短直线路径并执行。
        主要用于 approach→contact、contact→press_in 等短距离。
        """
        # 构造路径点（当前→目标）
        cur = self._lookup_ee_position()
        if cur is None:
            return False
        ps_cur = Pose()
        ps_cur.position.x = float(cur[0])
        ps_cur.position.y = float(cur[1])
        ps_cur.position.z = float(cur[2])
        ps_cur.orientation.w = 1.0
        ps_tgt = Pose()
        ps_tgt.position.x = float(target_pos[0])
        ps_tgt.position.y = float(target_pos[1])
        ps_tgt.position.z = float(target_pos[2])
        ps_tgt.orientation.w = 1.0
        
        req = GetCartesianPath.Request()
        req.group_name = self.planning_group
        req.link_name = self.ee_link
        req.header.frame_id = self.base_frame
        req.start_state.is_diff = False
        if self.current_joint_state is not None:
            req.start_state.joint_state = self.current_joint_state
        else:
            req.start_state.is_diff = True
        req.waypoints = [ps_cur, ps_tgt]
        req.max_step = float(max(0.001, eef_step))
        req.jump_threshold = float(max(0.0, jump_threshold))
        req.avoid_collisions = False
        
        try:
            fut = self.cartesian_client.call_async(req)
            start = time.time()
            while not fut.done():
                if time.time() - start > max_attempt_sec:
                    self.get_logger().error('Cartesian path service timeout')
                    return False
                time.sleep(0.02)
            res = fut.result()
            if res.fraction < 0.99:
                self.get_logger().error(f'Cartesian path incomplete, fraction={res.fraction:.2f}')
                return False
            return self.execute_trajectory(res.solution)
        except Exception as e:
            self.get_logger().error(f'Cartesian path call failed: {e}')
            return False
    
    def execute_trajectory(self, trajectory):
        """
        Execute a planned trajectory using the ExecuteTrajectory action.
        
        Args:
            trajectory: RobotTrajectory message to execute
            
        Returns:
            True if execution succeeded, False otherwise
        """
        goal_msg = ExecuteTrajectory.Goal()
        goal_msg.trajectory = trajectory
        
        self.get_logger().info('Executing trajectory...')
        
        # Send goal asynchronously
        send_goal_future = self.execute_trajectory_client.send_goal_async(goal_msg)
        
        # Wait for goal acceptance with timeout
        timeout_sec = 10.0
        start_time = time.time()
        while not send_goal_future.done():
            time.sleep(0.05)
            if time.time() - start_time > timeout_sec:
                self.get_logger().error('Timeout waiting for trajectory execution goal acceptance')
                return False
        
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Trajectory execution goal rejected')
            return False
        
        self.get_logger().info('Trajectory execution goal accepted, waiting for completion...')
        
        # Wait for result - calculate timeout based on trajectory duration
        if trajectory.joint_trajectory.points:
            last_point = trajectory.joint_trajectory.points[-1]
            traj_duration = last_point.time_from_start.sec + last_point.time_from_start.nanosec / 1e9
            timeout_sec = traj_duration + 15.0  # Extra buffer
        else:
            timeout_sec = 30.0
        
        result_future = goal_handle.get_result_async()
        start_time = time.time()
        while not result_future.done():
            time.sleep(0.05)
            if time.time() - start_time > timeout_sec:
                self.get_logger().error('Timeout waiting for trajectory execution result')
                return False
        
        result = result_future.result()
        if result.result.error_code.val == 1:  # SUCCESS
            self.get_logger().info('Trajectory execution completed successfully')
            return True
        else:
            self.get_logger().error(f'Trajectory execution failed with error: {result.result.error_code.val}')
            return False
    
    def move_arm_with_moveit(self, joint_positions):
        """
        Move arm using MoveIt plan + execute (more reliable than direct trajectory).
        
        Args:
            joint_positions: List of target joint positions
            
        Returns:
            True if movement succeeded, False otherwise
        """
        # Plan trajectory
        trajectory = self.plan_to_joint_positions(joint_positions)
        if trajectory is None:
            self.get_logger().error('Failed to plan trajectory')
            return False
        
        # Execute trajectory
        success = self.execute_trajectory(trajectory)
        if success:
            # Wait for arm to physically settle
            time.sleep(0.5)
        return success

    def move_arm_to_joint_positions(self, joint_positions, duration_sec=None):
        """Move arm to specified joint positions using MoveIt plan+execute"""
        # First try MoveIt plan+execute (more reliable)
        self.get_logger().info(f'Moving arm to: {[f"{j:.3f}" for j in joint_positions]} using MoveIt')
        success = self.move_arm_with_moveit(joint_positions)
        
        if success:
            # Verify we actually reached the target
            if self._verify_joint_positions(joint_positions, tolerance=0.05):
                return True
            else:
                self.get_logger().warn('MoveIt reported success but position verification failed')
        
        # Fallback to direct trajectory control
        self.get_logger().warn('MoveIt plan+execute failed, trying direct trajectory control...')
        success = self._move_arm_direct(joint_positions, duration_sec)
        
        if success:
            # Wait and verify position
            time.sleep(1.0)
            if self._verify_joint_positions(joint_positions, tolerance=0.1):
                return True
            else:
                self.get_logger().error('Direct control also failed position verification')
                return False
        return False
    
    def _verify_joint_positions(self, target_positions, tolerance=0.05):
        """
        Verify that current joint positions match target positions.
        
        Args:
            target_positions: Expected joint positions
            tolerance: Maximum allowed error in radians
            
        Returns:
            True if within tolerance, False otherwise
        """
        if self.current_joint_state is None:
            self.get_logger().warn('No current joint state available for verification')
            return True  # Assume success if we can't verify
        
        # Extract current positions for arm joints
        current_positions = []
        for joint_name in self.arm_joint_names:
            if joint_name in self.current_joint_state.name:
                idx = self.current_joint_state.name.index(joint_name)
                current_positions.append(self.current_joint_state.position[idx])
            else:
                self.get_logger().warn(f'Joint {joint_name} not found in current state')
                return True  # Can't verify, assume success
        
        if len(current_positions) != len(target_positions):
            return True  # Can't verify, assume success
        
        # Check each joint
        max_error = 0.0
        for i, (current, target) in enumerate(zip(current_positions, target_positions)):
            error = abs(current - target)
            max_error = max(max_error, error)
            if error > tolerance:
                self.get_logger().warn(
                    f'Joint {self.arm_joint_names[i]} position error: {error:.4f} rad '
                    f'(current: {current:.4f}, target: {target:.4f})')
        
        if max_error <= tolerance:
            self.get_logger().info(f'Position verification passed (max error: {max_error:.4f} rad)')
            return True
        else:
            self.get_logger().error(f'Position verification failed (max error: {max_error:.4f} rad > tolerance {tolerance})')
            return False
    
    def _move_arm_direct(self, joint_positions, duration_sec=None):
        """Move arm using direct FollowJointTrajectory action (fallback method)"""
        if duration_sec is None:
            duration_sec = self.arm_move_duration
        
        goal_msg = FollowJointTrajectory.Goal()
        
        trajectory = JointTrajectory()
        trajectory.joint_names = self.arm_joint_names
        
        point = JointTrajectoryPoint()
        point.positions = list(joint_positions)
        point.time_from_start = Duration(seconds=duration_sec).to_msg()
        
        trajectory.points.append(point)
        goal_msg.trajectory = trajectory
        
        self.get_logger().info(f'Moving arm to: {[f"{j:.3f}" for j in joint_positions]}')
        
        # Send goal asynchronously
        send_goal_future = self.arm_action_client.send_goal_async(goal_msg)
        
        # Wait for goal acceptance with timeout
        timeout_sec = 10.0
        start_time = time.time()
        while not send_goal_future.done():
            time.sleep(0.05)
            if time.time() - start_time > timeout_sec:
                self.get_logger().error('Timeout waiting for arm goal acceptance')
                return False
        
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Arm goal rejected')
            return False
        
        self.get_logger().info('Arm goal accepted, waiting for result...')
        
        # Wait for result with timeout
        result_future = goal_handle.get_result_async()
        timeout_sec = duration_sec + 10.0
        start_time = time.time()
        while not result_future.done():
            time.sleep(0.05)
            if time.time() - start_time > timeout_sec:
                self.get_logger().error('Timeout waiting for arm motion result')
                return False
        
        result = result_future.result()
        if result.result.error_code == 0:
            self.get_logger().info('Arm motion command completed')
            # Wait additional time for arm to physically settle
            time.sleep(0.3)
            return True
        else:
            self.get_logger().error(f'Arm motion failed, error: {result.result.error_code}')
            return False
    
    def move_gripper(self, gripper_position, duration_sec=None):
        """Control gripper (blocking with timeout)"""
        if duration_sec is None:
            duration_sec = self.gripper_duration
        
        goal_msg = FollowJointTrajectory.Goal()
        
        trajectory = JointTrajectory()
        trajectory.joint_names = self.gripper_joint_names
        
        point = JointTrajectoryPoint()
        point.positions = list(gripper_position)
        point.time_from_start = Duration(seconds=duration_sec).to_msg()
        
        trajectory.points.append(point)
        goal_msg.trajectory = trajectory
        
        gripper_state = "closing" if gripper_position[0] > 0.01 else "opening"
        self.get_logger().info(f'Gripper {gripper_state}...')
        
        # Send goal asynchronously
        send_goal_future = self.gripper_action_client.send_goal_async(goal_msg)
        
        # Wait for goal acceptance with timeout
        timeout_sec = 5.0
        start_time = time.time()
        while not send_goal_future.done():
            time.sleep(0.05)
            if time.time() - start_time > timeout_sec:
                self.get_logger().error('Timeout waiting for gripper goal acceptance')
                return False
        
        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Gripper goal rejected')
            return False
        
        self.get_logger().info('Gripper goal accepted, waiting for result...')
        
        # Wait for result with timeout
        result_future = goal_handle.get_result_async()
        timeout_sec = duration_sec + 5.0
        start_time = time.time()
        while not result_future.done():
            time.sleep(0.05)
            if time.time() - start_time > timeout_sec:
                self.get_logger().error('Timeout waiting for gripper result')
                return False
        
        result = result_future.result()
        if result.result.error_code == 0:
            self.get_logger().info(f'Gripper {gripper_state} complete')
            time.sleep(0.3)  # Wait for gripper to physically settle
            return True
        else:
            self.get_logger().error(f'Gripper motion failed, error: {result.result.error_code}')
            return False
    
    def open_gripper(self):
        """Open the gripper"""
        return self.move_gripper(self.gripper_open, duration_sec=1.5)
    
    def close_gripper(self):
        """Close the gripper"""
        return self.move_gripper(self.gripper_closed, duration_sec=1.5)
    
    def move_to_home(self):
        """Move to HOME position"""
        self.get_logger().info('Moving to HOME position...')
        return self.move_arm_to_joint_positions(self.home_position, 3.0)  # Longer duration for reliable movement
    
    def move_to_drop_zone(self, color):
        """Move to drop zone for specified color"""
        drop_name = self.color_drop_map.get(color, 'drop_green')
        
        if drop_name == 'drop_green':
            position = self.drop_green_position
        elif drop_name == 'drop_blue':
            position = self.drop_blue_position
        else:
            position = self.drop_green_position
        
        self.get_logger().info(f'Moving to {drop_name} for {color} cube...')
        return self.move_arm_to_joint_positions(position, 3.0)  # Use longer duration for drop zone movement
    
    def _clear_detections(self):
        """Clear all cube detections and history"""
        self.latest_cubes = {'green': [], 'blue': []}
        self.detection_history = {'green': [], 'blue': []}
        self.get_logger().info('Cleared old cube detections and history')
    
    def _select_cube(self):
        """Select a confirmed cube to pick based on priority"""
        for color in self.sorting_priority:
            confirmed = self._get_confirmed_cubes(color)
            if confirmed:
                # Select the first confirmed cube
                pos_base = confirmed[0]
                
                # Remove this cube from history to prevent re-picking
                self.detection_history[color] = [
                    h for h in self.detection_history[color]
                    if np.sqrt(
                        (h['position'][0] - pos_base[0])**2 +
                        (h['position'][1] - pos_base[1])**2 +
                        (h['position'][2] - pos_base[2])**2
                    ) > self.detection_distance_threshold
                ]
                
                self.get_logger().info(
                    f'Selected CONFIRMED {color} cube at base frame: '
                    f'x={pos_base[0]:.3f}, y={pos_base[1]:.3f}, z={pos_base[2]:.3f}')
                return color, pos_base
        
        return None, None
    
    def _workflow_tick(self):
        """State machine tick"""
        # Allow disabling the original sorting FSM without changing defaults
        if not getattr(self, 'enable_sorting', True):
            return
        if self._moving_now:
            return
        
        if self.workflow_state == "idle":
            # Start workflow
            self.get_logger().info('=' * 40)
            self.get_logger().info('Starting cube sorting workflow')
            self.get_logger().info('=' * 40)
            
            self._moving_now = True
            try:
                self._clear_detections()
                self.open_gripper()
                time.sleep(0.5)
                self.move_to_home()
                self.workflow_state = "detecting"
                self._detection_start_time = self.get_clock().now()  # Start timing
                self.get_logger().info('At HOME position, waiting for cube detection...')
            finally:
                self._moving_now = False
        
        elif self.workflow_state == "detecting":
            # Non-blocking wait for detection (allow subscription callbacks to run)
            if self._detection_start_time is not None:
                elapsed = (self.get_clock().now() - self._detection_start_time).nanoseconds / 1e9
                if elapsed < self.detection_wait:
                    return  # Still waiting, let other callbacks run
                self._detection_start_time = None  # Done waiting
            
            color, position = self._select_cube()
            
            if color is not None and position is not None:
                self.current_cube_color = color
                self.current_cube_position = position
                self.workflow_state = "picking"
                self.get_logger().info(f'Found CONFIRMED {color} cube to pick at {position}')
            else:
                # Check detection status
                total_raw = sum(len(v) for v in self.latest_cubes.values())
                total_confirmed = sum(len(self._get_confirmed_cubes(c)) for c in self.sorting_priority)
                
                if total_raw > 0 and total_confirmed == 0:
                    # Detections exist but not yet confirmed - keep waiting
                    self.get_logger().info(
                        f'Detected {total_raw} cubes, waiting for confirmation '
                        f'({self.detection_confirm_count} frames needed)...')
                    self._detection_start_time = self.get_clock().now()
                elif total_raw == 0:
                    self.get_logger().info('No cubes detected, waiting...')
                    self._detection_start_time = self.get_clock().now()
                # Stay in detecting state
        
        elif self.workflow_state == "picking":
            # Execute pick operation using IK
            self._moving_now = True
            try:
                self.get_logger().info(f'Picking {self.current_cube_color} cube at position: '
                                       f'x={self.current_cube_position[0]:.3f}, '
                                       f'y={self.current_cube_position[1]:.3f}, '
                                       f'z={self.current_cube_position[2]:.3f}')
                
                # Execute pick sequence: pre-grasp -> grasp -> lift
                success = self.pick_cube(self.current_cube_position)
                
                if success:
                    self.workflow_state = "placing"
                    self.get_logger().info('Cube grasped successfully, moving to drop zone...')
                else:
                    self.get_logger().error('Pick operation failed, returning to detect...')
                    self.open_gripper()
                    self.move_to_home()
                    self.workflow_state = "detecting"
                    self._detection_start_time = self.get_clock().now()
            finally:
                self._moving_now = False
        
        elif self.workflow_state == "placing":
            # Execute place operation
            self._moving_now = True
            try:
                # Move to drop zone
                self.get_logger().info(f'Moving to drop zone for {self.current_cube_color}...')
                self.move_to_drop_zone(self.current_cube_color)
                time.sleep(0.5)  # Wait for arm to fully settle at drop zone
                
                # Release cube (arm is now at drop position)
                self.open_gripper()
                time.sleep(0.5)  # Wait for gripper to fully open
                
                self.get_logger().info(f'Dropped {self.current_cube_color} cube at drop zone')
                
                # Clear current cube info
                self.current_cube_color = None
                self.current_cube_position = None
                
                # Return to home position for next detection cycle
                self.get_logger().info('Returning to HOME position...')
                success = self.move_to_home()
                time.sleep(0.5)  # Wait for arm to settle at home
                
                if success:
                    self.get_logger().info('Returned to HOME, starting new detection cycle...')
                else:
                    self.get_logger().warn('Failed to return to HOME, retrying...')
                    self.move_to_home()
                    time.sleep(0.5)
                
                # Clear detection history and start fresh detection
                self._clear_detections()
                self._detection_start_time = self.get_clock().now()
                self.workflow_state = "detecting"
            finally:
                self._moving_now = False
    
    def run_sorting_cycle(self):
        """Run a complete sorting cycle manually"""
        self.get_logger().info('Starting manual sorting cycle...')
        
        # Move to home
        self.open_gripper()
        self.move_to_home()
        
        # Wait for detections
        self.get_logger().info('Waiting for cube detections...')
        time.sleep(self.detection_wait)
        
        # Process all detected cubes
        while True:
            color, position = self._select_cube()
            
            if color is None:
                self.get_logger().info('No more cubes to sort')
                break
            
            self.get_logger().info(f'Sorting {color} cube at {position}')
            
            # Pick
            self.close_gripper()
            time.sleep(0.5)
            
            # Place
            self.move_to_drop_zone(color)
            self.open_gripper()
            time.sleep(0.5)
            
            # Return home for next detection
            self.move_to_home()
            time.sleep(self.detection_wait)
        
        self.get_logger().info('Sorting cycle complete!')
        return True


def main(args=None):
    """Main function"""
    rclpy.init(args=args)
    
    node = CubeSorter()
    
    # Use MultiThreadedExecutor to allow concurrent callback processing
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

