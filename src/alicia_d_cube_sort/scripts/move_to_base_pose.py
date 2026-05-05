#!/usr/bin/env python3
"""Stage1 Y-align + stage2 refine + final reach. Optional fixed tool orientation from stage2_ref_rpy_deg."""

import json
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
import tf2_ros
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

from geometry_msgs.msg import PoseArray, PoseStamped
from control_msgs.action import FollowJointTrajectory
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, RobotTrajectory
from moveit_msgs.srv import GetMotionPlan, GetPositionIK
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# Stage1 position-only IK: euler fallback grid (deg, scipy seq). TF orientation is tried first.
# moveit_msgs/MoveItErrorCodes (common)
_MOVEIT_ERR_NAME = {
    1: 'SUCCESS',
    0: 'UNDEFINED',
    99999: 'FAILURE',
    -1: 'PLANNING_FAILED',
    -2: 'INVALID_MOTION_PLAN',
    -3: 'MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE',
    -4: 'CONTROL_FAILED',
    -5: 'UNABLE_TO_AQUIRE_SENSOR_DATA',
    -6: 'TIMED_OUT',
    -7: 'PREEMPTED',
}

_IK_POS_EULER_DEG: List[Tuple[float, float, float]] = [
    (0, 180, 0), (0, 180, 180), (0, 180, 90), (0, 180, -90),
    (0, 150, 0), (0, 150, 180), (0, 120, 0), (0, 120, 180),
    (0, 90, 0), (0, 90, 180),
    (30, 180, 0), (-30, 180, 0), (30, 180, 180), (-30, 180, 180),
    (0, 0, 179), (0, 0, -179), (0, 0, 90), (0, 0, -90),
    (0, 60, 0), (0, 60, 180), (45, 180, 0), (-45, 180, 0),
]


class MoveToBasePose(Node):
    def __init__(self):
        super().__init__('move_to_base_pose')
        self._declare_params()
        self._load_params()

        self.plan_client = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        self.exec_client = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')

        self.get_logger().info('Waiting for MoveIt services...')
        self.plan_client.wait_for_service()
        self.ik_client.wait_for_service()
        self.exec_client.wait_for_server()
        self.get_logger().info('Connected: /compute_ik /plan_kinematic_path /execute_trajectory')

        self._current_joint_state: Optional[JointState] = None
        self._busy = False
        self._last_cmd_time = 0.0
        self._align_reference_rpy_deg: Optional[Tuple[float, float, float]] = None
        self._q_tool_ref_xyzw: Optional[Tuple[float, float, float, float]] = None
        self._exec_diag_remaining = 0
        self._latest_by_label: Dict[str, Tuple[float, float, float]] = {}
        self._latest_targets: Optional[PoseArray] = None
        self._startup_home_done = False
        self._startup_home_timer = None
        self.gripper_action_client = ActionClient(
            self, FollowJointTrajectory, self.gripper_follow_action
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
        self.create_subscription(String, self.command_topic, self._on_cmd, 10)
        self.create_subscription(String, self.buttons_info_topic, self._on_buttons_info, 10)
        self.create_subscription(PoseArray, self.target_topic, self._on_targets, 10)
        self.create_subscription(PoseStamped, self.input_topic, self._on_target_pose, 10)
        self.status_pub = self.create_publisher(String, '/move_to_base_status', 10)
        self._status_timer = self.create_timer(1.0, self._publish_ready_heartbeat)
        self.get_logger().info(
            f'Command (button/label): String "{self.command_topic}" — e.g. class name from vision, '
            f'or index "0", or "x y z". Cache: "{self.buttons_info_topic}". '
            f'Optional PoseStamped: {self.input_topic}'
        )
        # One-shot: after node starts spinning and /joint_states arrives, auto move to home joints.
        self._startup_home_timer = self.create_timer(0.5, self._maybe_do_startup_home)

    def _declare_params(self):
        self.declare_parameter('command_topic', '/move_to_base_cmd')
        self.declare_parameter('buttons_info_topic', '/vision/buttons_info')
        self.declare_parameter('target_topic', '/vision/buttons')
        self.declare_parameter('target_index', 0)
        self.declare_parameter('input_topic', '/move_to_base_target')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('planning_group', 'Alicia')
        self.declare_parameter('ee_link', 'gripper_center')
        self.declare_parameter('arm_joint_names', ['Joint1', 'Joint2', 'Joint3', 'Joint4', 'Joint5', 'Joint6'])
        self.declare_parameter('min_interval_sec', 0.5)
        self.declare_parameter('planning_time_sec', 6.0)
        self.declare_parameter('attempts', 8)
        self.declare_parameter('vel_scale', 0.08)
        self.declare_parameter('acc_scale', 0.08)
        self.declare_parameter('ik_timeout_sec', 1.2)
        self.declare_parameter('ik_attempts', 6)
        self.declare_parameter('ik_euler_sequence', 'xyz')
        # Scene-aware command: outside/inside can use different left offsets.
        # Command examples:
        #   "outside up" / "inside 3" / "go outside down"
        self.declare_parameter('default_scene', 'outside')
        self.declare_parameter('target_offset_left_outside_m', 0.00)
        self.declare_parameter('target_offset_left_inside_m', -0.02)
        self.declare_parameter('target_offset_up_outside_m', 0.06)
        self.declare_parameter('target_offset_up_inside_m', 0.04)
        self.declare_parameter('target_offset_forward_m', -0.025)
        self.declare_parameter('target_offset_left_m', -0.02)
        self.declare_parameter('target_offset_up_m', 0.06)
        self.declare_parameter('stage1_enable', True)
        self.declare_parameter('stage1_x_travel_max_fraction', 0.25)
        self.declare_parameter('y_align_height_above_m', 0.03)
        self.declare_parameter('y_align_backoff_m', 0.14)
        self.declare_parameter('stage2_enable', True)
        # Fixed tool pose in base_frame: RPY (deg) -> quaternion once; used for stage1/2/final IK when enabled.
        self.declare_parameter('stage2_ref_rpy_deg', [9.897, 87.312, -167.509])
        # If true: quaternion from stage2_ref_rpy_deg + ik_euler_sequence for stage1 / stage2 prepend / final.
        self.declare_parameter('use_fixed_tool_orientation', True)
        # True = center on TF pose after stage1; False = center on stage2_ref_rpy_deg (taught).
        self.declare_parameter('stage2_prefer_align_snapshot_rpy', False)
        self.declare_parameter('stage2_rpy_half_range_deg', 10.0)
        self.declare_parameter('stage2_rpy_step_deg', 5.0)
        self.declare_parameter('stage2_joint_goal_tolerance_rad', 0.06)
        self.declare_parameter('stage2_vel_scale', 0.12)
        # If taught-centered grid yields nothing, retry ±range around stage1 TF RPY (small wrist move).
        self.declare_parameter('stage2_fallback_snapshot_on_fail', True)
        self.declare_parameter('reach_target_after_stage2', True)
        self.declare_parameter('stage1_try_tf_orientation_first', True)
        self.declare_parameter('home_joint_deg', [-21.0, -8.0, -19.0, 25.0, 75.0, -2.0])
        # self.declare_parameter('home_joint_deg', [0.0, 14.7, -17.0, 0.0, 45.0, 0.0])        
        # Panel observation pose (deg) for elevator outside: 6 joints.
        # Command: "panel_pose"
        self.declare_parameter('panel_joint_deg', [0.0, 45.0, 8.0, 0.0, -10.0, 0.0])
        # Outdoor reset pose (rad), used after outside press before navigation continues.
        # Command: "outdoor_panel_pose"
        self.declare_parameter(
            'outdoor_panel_joint_rad',
            [0.0, 0.257708772364787, -0.29759227284, 0.0, 1.313087554430109, 0.0],
        )
        self.declare_parameter('startup_move_to_home', True)
        self.declare_parameter('return_home_after_move', True)
        # Outside move post-action reset strategy:
        # True  -> auto return to outdoor_panel_joint_rad
        # False -> keep current pose (no auto reset for outside)
        self.declare_parameter('return_outside_to_panel_after_move', True)
        self.declare_parameter('startup_close_gripper', True)
        self.declare_parameter('gripper_follow_action', '/Gripper_controller/follow_joint_trajectory')
        self.declare_parameter('gripper_joint_name', 'Gripper')
        self.declare_parameter('gripper_close_position', 0.024)
        self.declare_parameter('gripper_close_duration_s', 1.2)

    def _load_params(self):
        self.command_topic = str(self.get_parameter('command_topic').value)
        self.buttons_info_topic = str(self.get_parameter('buttons_info_topic').value)
        self.target_topic = str(self.get_parameter('target_topic').value)
        self.target_index = int(self.get_parameter('target_index').value)
        self.input_topic = str(self.get_parameter('input_topic').value)
        self.default_scene = str(self.get_parameter('default_scene').value).strip().lower()
        if self.default_scene not in ('outside', 'inside'):
            self.default_scene = 'outside'
        self.target_offset_left_outside_m = float(self.get_parameter('target_offset_left_outside_m').value)
        self.target_offset_left_inside_m = float(self.get_parameter('target_offset_left_inside_m').value)
        self.target_offset_up_outside_m = float(self.get_parameter('target_offset_up_outside_m').value)
        self.target_offset_up_inside_m = float(self.get_parameter('target_offset_up_inside_m').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.planning_group = str(self.get_parameter('planning_group').value)
        self.ee_link = str(self.get_parameter('ee_link').value)
        self.arm_joint_names = [str(j) for j in self.get_parameter('arm_joint_names').value]
        self.min_interval_sec = float(self.get_parameter('min_interval_sec').value)
        self.target_offset_forward_m = float(self.get_parameter('target_offset_forward_m').value)
        self.target_offset_left_m = float(self.get_parameter('target_offset_left_m').value)
        self.target_offset_up_m = float(self.get_parameter('target_offset_up_m').value)
        self.stage1_enable = bool(self.get_parameter('stage1_enable').value)
        self.stage1_x_travel_max_fraction = float(self.get_parameter('stage1_x_travel_max_fraction').value)
        self.y_align_height_above_m = float(self.get_parameter('y_align_height_above_m').value)
        self.y_align_backoff_m = float(self.get_parameter('y_align_backoff_m').value)
        self.stage2_enable = bool(self.get_parameter('stage2_enable').value)
        self.stage2_prefer_align_snapshot_rpy = bool(
            self.get_parameter('stage2_prefer_align_snapshot_rpy').value
        )
        self.stage2_rpy_half_range_deg = float(self.get_parameter('stage2_rpy_half_range_deg').value)
        self.stage2_rpy_step_deg = float(self.get_parameter('stage2_rpy_step_deg').value)
        self.stage2_joint_goal_tolerance_rad = float(
            self.get_parameter('stage2_joint_goal_tolerance_rad').value
        )
        self.stage2_vel_scale = float(self.get_parameter('stage2_vel_scale').value)
        self.stage2_fallback_snapshot_on_fail = bool(
            self.get_parameter('stage2_fallback_snapshot_on_fail').value
        )
        self.reach_target_after_stage2 = bool(self.get_parameter('reach_target_after_stage2').value)
        self.stage1_try_tf_orientation_first = bool(
            self.get_parameter('stage1_try_tf_orientation_first').value
        )
        home_deg_raw = self.get_parameter('home_joint_deg').value
        self.home_joint_rad: List[float] = []
        if isinstance(home_deg_raw, (list, tuple)) and len(home_deg_raw) >= len(self.arm_joint_names):
            self.home_joint_rad = [math.radians(float(v)) for v in home_deg_raw[:len(self.arm_joint_names)]]
        else:
            self.home_joint_rad = [math.radians(v) for v in (-21.0, -8.0, -19.0, 25.0, 85.0, -2.0)]

        panel_deg_raw = self.get_parameter('panel_joint_deg').value
        self.panel_joint_rad: List[float] = []
        if isinstance(panel_deg_raw, (list, tuple)) and len(panel_deg_raw) >= len(self.arm_joint_names):
            try:
                self.panel_joint_rad = [
                    math.radians(float(v)) for v in panel_deg_raw[: len(self.arm_joint_names)]
                ]
            except (TypeError, ValueError):
                self.panel_joint_rad = []
        if not self.panel_joint_rad:
            self.panel_joint_rad = [math.radians(v) for v in (0.0, 45.0, 8.0, 0.0, -10.0, 0.0)]

        outdoor_panel_rad_raw = self.get_parameter('outdoor_panel_joint_rad').value
        self.outdoor_panel_joint_rad: List[float] = []
        if isinstance(outdoor_panel_rad_raw, (list, tuple)) and len(outdoor_panel_rad_raw) >= len(self.arm_joint_names):
            try:
                self.outdoor_panel_joint_rad = [
                    float(v) for v in outdoor_panel_rad_raw[: len(self.arm_joint_names)]
                ]
            except (TypeError, ValueError):
                self.outdoor_panel_joint_rad = []
        if not self.outdoor_panel_joint_rad:
            self.outdoor_panel_joint_rad = [0.0, 0.257708772364787, -0.29759227284, 0.0, 1.313087554430109, 0.0]

        self.indoor_panel_joint_rad =[math.radians(v) for v in (-21.0, -8.0, -19.0, 25.0, 85.0, -2.0)]
        self.startup_move_to_home = bool(self.get_parameter('startup_move_to_home').value)
        self.return_home_after_move = bool(self.get_parameter('return_home_after_move').value)
        self.return_outside_to_panel_after_move = bool(
        
            self.get_parameter('return_outside_to_panel_after_move').value
        )
        self.startup_close_gripper = bool(self.get_parameter('startup_close_gripper').value)
        self.gripper_follow_action = str(self.get_parameter('gripper_follow_action').value)
        self.gripper_joint_name = str(self.get_parameter('gripper_joint_name').value)
        self.gripper_close_position = float(self.get_parameter('gripper_close_position').value)
        self.gripper_close_duration_s = max(0.2, float(self.get_parameter('gripper_close_duration_s').value))
        s2 = self.get_parameter('stage2_ref_rpy_deg').value
        self.stage2_ref_rpy_deg: Optional[Tuple[float, float, float]] = None
        if isinstance(s2, (list, tuple)) and len(s2) >= 3:
            try:
                self.stage2_ref_rpy_deg = (float(s2[0]), float(s2[1]), float(s2[2]))
            except (TypeError, ValueError):
                pass
        self.use_fixed_tool_orientation = bool(self.get_parameter('use_fixed_tool_orientation').value)
        self._q_tool_ref_xyzw = None
        if self.use_fixed_tool_orientation and self.stage2_ref_rpy_deg is not None:
            seq = str(self.get_parameter('ik_euler_sequence').value or 'xyz')
            r0, p0, y0 = self.stage2_ref_rpy_deg
            q = R.from_euler(seq, [r0, p0, y0], degrees=True).as_quat()
            self._q_tool_ref_xyzw = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            self.get_logger().info(
                f'Fixed tool orientation: RPY(deg)={self.stage2_ref_rpy_deg} seq={seq} -> quat_xyzw={self._q_tool_ref_xyzw}'
            )
        elif self.use_fixed_tool_orientation:
            self.get_logger().warn('use_fixed_tool_orientation true but stage2_ref_rpy_deg invalid; using TF/euler fallbacks')
            self.use_fixed_tool_orientation = False

    def _on_joint_state(self, msg: JointState):
        self._current_joint_state = msg

    def _on_buttons_info(self, msg: String):
        """Vision JSON: detections[].cls -> base_pose {x,y,z} in base frame."""
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        cache: Dict[str, Tuple[float, float, float]] = {}
        for d in data.get('detections', []) or []:
            cls = str(d.get('cls', '')).strip()
            bp = d.get('base_pose', {}) or {}
            if not cls:
                continue
            try:
                cache[cls] = (float(bp.get('x', 0.0)), float(bp.get('y', 0.0)), float(bp.get('z', 0.0)))
            except (TypeError, ValueError):
                continue
        self._latest_by_label = cache

    def _on_targets(self, msg: PoseArray):
        self._latest_targets = msg

    def _resolve_command_to_xyz(self, token: str) -> Optional[Tuple[float, float, float]]:
        token = token.strip()
        if not token:
            return None
        low = token.lower()
        # Accept command forms from BT: "go up" / "go down" / "go <label>"
        if low.startswith("go "):
            token = token[3:].strip()
            if not token:
                return None
        t = token.replace(',', ' ').split()
        if len(t) == 3:
            try:
                return (float(t[0]), float(t[1]), float(t[2]))
            except ValueError:
                pass
        if token in self._latest_by_label:
            return self._latest_by_label[token]
        try:
            idx = int(token)
        except ValueError:
            return None
        if self._latest_targets is None or not self._latest_targets.poses:
            return None
        if idx < 0 or idx >= len(self._latest_targets.poses):
            idx = self.target_index if 0 <= self.target_index < len(self._latest_targets.poses) else 0
        p = self._latest_targets.poses[idx].position
        return (float(p.x), float(p.y), float(p.z))

    def _parse_scene_command(self, raw: str) -> Tuple[str, str]:
        """
        Parse optional scene prefix from command.
        Supported:
          - "outside <token>" / "inside <token>"
          - "go outside <token>" / "go inside <token>"
          - legacy "<token>" -> default_scene
        """
        scene = self.default_scene
        token = raw.strip()
        parts = token.replace(',', ' ').split()
        if not parts:
            return scene, token
        p0 = parts[0].lower()
        if p0 in ('outside', 'inside'):
            scene = p0
            token = ' '.join(parts[1:]).strip()
            return scene, token
        if p0 == 'go' and len(parts) >= 2 and parts[1].lower() in ('outside', 'inside'):
            scene = parts[1].lower()
            token = ' '.join(parts[2:]).strip()
            return scene, token
        return scene, token

    def _on_cmd(self, msg: String):
        if self._busy:
            self.get_logger().warn('Busy; ignore command')
            return
        if time.time() - self._last_cmd_time < self.min_interval_sec:
            self.get_logger().warn('Command too frequent; ignore')
            return
        raw = msg.data.strip()
        if not raw:
            return
        # Special command: move all arm joints to a taught pose (deg).
        # Example: "panel_pose" (default from panel_joint_deg)
        if raw.strip().lower() in ("panel_pose", "panel", "observe_panel"):
            if len(self.panel_joint_rad) != len(self.arm_joint_names):
                self.get_logger().warn('panel_pose: panel_joint_deg length mismatch')
                self._publish_status('fail')
                return
            degs = [round(math.degrees(v), 1) for v in self.panel_joint_rad]
            self.get_logger().info(f'Command -> panel_pose joints(deg)={degs}')
            self._dispatch_joint_pose(self.panel_joint_rad, tag='panel_pose')
            return
        # Special command: move to outside reset pose explicitly.
        # Example: "outdoor_panel_pose"
        if raw.strip().lower() in ("outdoor_panel_pose", "outdoor_panel", "outside_reset_pose"):
            if len(self.outdoor_panel_joint_rad) != len(self.arm_joint_names):
                self.get_logger().warn('outdoor_panel_pose: outdoor_panel_joint_rad length mismatch')
                self._publish_status('fail')
                return
            degs = [round(math.degrees(v), 1) for v in self.outdoor_panel_joint_rad]
            self.get_logger().info(f'Command -> outdoor_panel_pose joints(deg)={degs}')
            self._dispatch_joint_pose(self.outdoor_panel_joint_rad, tag='outdoor_panel_pose')
            return
        # Special command: move to home joint pose explicitly (no button click semantics).
        # Example: "home_pose"
        if raw.strip().lower() in ("home_pose", "home", "arm_home"):
            if len(self.home_joint_rad) != len(self.arm_joint_names):
                self.get_logger().warn('home_pose: home_joint_deg length mismatch')
                self._publish_status('fail')
                return
            degs = [round(math.degrees(v), 1) for v in self.home_joint_rad]
            self.get_logger().info(f'Command -> home_pose joints(deg)={degs}')
            self._dispatch_joint_pose(self.home_joint_rad, tag='home_pose')
            return
        # Special command: adjust Joint1 only (deg) while keeping other joints unchanged.
        # Example: "joint1_deg -30"
        parts = raw.replace(",", " ").split()
        if len(parts) >= 2 and parts[0].lower() in ("joint1_deg", "j1_deg", "elev_joint1_deg"):
            try:
                deg = float(parts[1])
            except ValueError:
                self.get_logger().warn(f'Invalid joint1_deg value: "{raw}"')
                return
            self.get_logger().info(f'Command -> set Joint1 to {deg:.1f} deg (token="{raw}")')
            self._dispatch_joint1_deg(deg)
            return
        scene, token = self._parse_scene_command(raw)
        xyz = self._resolve_command_to_xyz(token)
        if xyz is None:
            labels = ', '.join(sorted(self._latest_by_label.keys())) if self._latest_by_label else '<empty>'
            self.get_logger().warn(f'Unknown target "{raw}". Cached labels: {labels}')
            return
        self.get_logger().info(f'Command -> scene={scene} target={xyz} (token="{raw}")')
        self._dispatch_move(xyz, scene)

    def _dispatch_joint_pose(self, joint_positions_rad: List[float], tag: str) -> None:
        if self._busy:
            return
        self._busy = True
        threading.Thread(
            target=self._run_joint_pose, args=(list(joint_positions_rad), str(tag)), daemon=True
        ).start()

    def _run_joint_pose(self, joint_positions_rad: List[float], tag: str) -> None:
        ok = False
        try:
            if len(joint_positions_rad) != len(self.arm_joint_names):
                self.get_logger().error(f'{tag}: joint length mismatch')
                ok = False
            else:
                ok, _ = self._move_joints(joint_positions_rad, start_joint_state=self._current_joint_state)
            if ok:
                self._last_cmd_time = time.time()
                self.get_logger().info(f'{tag}: move done')
            else:
                self.get_logger().error(f'{tag}: move failed')
            self._publish_status('success' if ok else 'fail')
        finally:
            self._busy = False

    def _dispatch_joint1_deg(self, deg: float) -> None:
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._run_joint1_deg, args=(float(deg),), daemon=True).start()

    def _run_joint1_deg(self, deg: float) -> None:
        ok = False
        try:
            ok = self._move_joint1_deg(deg)
            if ok:
                self._last_cmd_time = time.time()
                self.get_logger().info('Joint1 move done')
            else:
                self.get_logger().error('Joint1 move failed')
            self._publish_status('success' if ok else 'fail')
        finally:
            self._busy = False

    def _joint_positions_from_joint_state(self, js: JointState) -> Optional[List[float]]:
        """Extract positions for self.arm_joint_names from a JointState (tolerate namespace prefixes)."""
        if js is None or not js.name or not js.position:
            return None
        name_to_pos = {}
        for n, p in zip(js.name, js.position):
            name_to_pos[str(n)] = float(p)
            name_to_pos[self._joint_short_name(str(n))] = float(p)
        out: List[float] = []
        for jn in self.arm_joint_names:
            v = name_to_pos.get(jn)
            if v is None:
                v = name_to_pos.get(self._joint_short_name(jn))
            if v is None:
                return None
            out.append(float(v))
        return out

    def _move_joint1_deg(self, deg: float) -> bool:
        if self._current_joint_state is None:
            self.get_logger().warn('joint1_deg: missing /joint_states; cannot keep other joints unchanged')
            return False
        override = JointState()
        override.name = ['Joint1']
        override.position = [math.radians(float(deg))]
        merged = self._merge_joint_positions(self._current_joint_state, override)
        joints = self._joint_positions_from_joint_state(merged)
        if joints is None:
            self.get_logger().warn('joint1_deg: failed to extract merged joint positions')
            return False
        ok, _ = self._move_joints(joints, start_joint_state=self._current_joint_state)
        return ok

    def _on_target_pose(self, msg: PoseStamped):
        if self._busy:
            self.get_logger().warn('Busy; ignore target')
            return
        if time.time() - self._last_cmd_time < self.min_interval_sec:
            self.get_logger().warn('Command too frequent; ignore')
            return
        p = msg.pose.position
        self._dispatch_move((float(p.x), float(p.y), float(p.z)), self.default_scene)

    def _dispatch_move(self, target: Tuple[float, float, float], scene: str) -> None:
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._run_move, args=(target, scene), daemon=True).start()

    def _run_move(self, target: Tuple[float, float, float], scene: str) -> None:
        ok = False
        try:
            ok = self._pipeline(target, scene)
            if ok:
                self._last_cmd_time = time.time()
                self.get_logger().info('Move done')
            else:
                self.get_logger().error('Move failed')
            # self._publish_status('success' if ok else 'fail')
            scene_low = str(scene).strip().lower()
            if scene_low == 'outside':
                if self.return_outside_to_panel_after_move:
                    panel_ok = self._move_outdoor_panel_joints('post-move outside return')
                    if not panel_ok:
                        self.get_logger().warn('post-move outside return to outdoor_panel failed')
                    ok = ok and panel_ok
            elif self.return_home_after_move:
                home_ok = self._move_home_joints('post-move return')
                if not home_ok:
                    self.get_logger().warn('post-move return home failed')
                ok = ok and home_ok
            self._publish_status('success' if ok else 'fail')
        finally:
            self._busy = False

    def _publish_status(self, value: str) -> None:
        msg = String()
        msg.data = str(value)
        self.status_pub.publish(msg)

    def _publish_ready_heartbeat(self) -> None:
        # Publish readiness periodically so BT can gate command dispatch
        # until startup home is complete and node is idle.
        if self._startup_home_done and (not self._busy):
            self._publish_status('ready')

    def _maybe_do_startup_home(self) -> None:
        if self._startup_home_done:
            if self._startup_home_timer is not None:
                self._startup_home_timer.cancel()
                self._startup_home_timer = None
            return
        if not self.startup_move_to_home:
            self._startup_home_done = True
            self._publish_status('ready')
            if self._startup_home_timer is not None:
                self._startup_home_timer.cancel()
                self._startup_home_timer = None
            return
        if self._busy or self._current_joint_state is None:
            return
        self._busy = True
        self._startup_home_done = True
        threading.Thread(target=self._run_startup_home, daemon=True).start()

    def _run_startup_home(self) -> None:
        try:
            home_ok = self._move_home_joints('startup init')
            close_ok = True
            if home_ok and self.startup_close_gripper:
                close_ok = self._close_gripper('startup init')
            if home_ok and close_ok:
                self.get_logger().info('startup home done')
                if self.startup_close_gripper:
                    self.get_logger().info('startup gripper close done')
                self._publish_status('ready')
            else:
                self.get_logger().error('startup home failed')
                if home_ok and not close_ok:
                    self.get_logger().error('startup gripper close failed')
                self._publish_status('fail')
        finally:
            self._busy = False
            if self._startup_home_timer is not None:
                self._startup_home_timer.cancel()
                self._startup_home_timer = None

    def _close_gripper(self, tag: str) -> bool:
        if not self.gripper_action_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error(f'{tag}: gripper action not available: {self.gripper_follow_action}')
            return False
        goal_msg = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = [self.gripper_joint_name]
        pt = JointTrajectoryPoint()
        pt.positions = [float(self.gripper_close_position)]
        pt.time_from_start = Duration(seconds=float(self.gripper_close_duration_s)).to_msg()
        traj.points = [pt]
        goal_msg.trajectory = traj
        self.get_logger().info(
            f"{tag}: closing gripper {self.gripper_joint_name} to {self.gripper_close_position:.4f}"
        )
        send_future = self.gripper_action_client.send_goal_async(goal_msg)
        deadline = time.time() + 4.0
        while rclpy.ok() and not send_future.done():
            if time.time() > deadline:
                self.get_logger().error(f'{tag}: gripper goal acceptance timeout')
                return False
            time.sleep(0.02)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(f'{tag}: gripper goal rejected')
            return False
        result_future = goal_handle.get_result_async()
        deadline = time.time() + self.gripper_close_duration_s + 6.0
        while rclpy.ok() and not result_future.done():
            if time.time() > deadline:
                self.get_logger().error(f'{tag}: gripper result timeout')
                return False
            time.sleep(0.02)
        res = result_future.result()
        if res is None:
            self.get_logger().error(f'{tag}: gripper result is None')
            return False
        return getattr(res.result, 'error_code', 1) == 0

    def _move_home_joints(self, tag: str) -> bool:
        if len(self.home_joint_rad) != len(self.arm_joint_names):
            self.get_logger().error(
                f'{tag}: home_joint_deg length mismatch, expected {len(self.arm_joint_names)}'
            )
            return False
        self.get_logger().info(f'{tag}: moving to home joints (deg)=[-21,-8,-19,25,85,-2]')
        ok, _ = self._move_joints(self.home_joint_rad, start_joint_state=self._current_joint_state)
        return ok

    def _move_outdoor_panel_joints(self, tag: str) -> bool:
        if len(self.outdoor_panel_joint_rad) != len(self.arm_joint_names):
            self.get_logger().error(
                f'{tag}: outdoor_panel_joint_rad length mismatch, expected {len(self.arm_joint_names)}'
            )
            return False
        degs = [round(math.degrees(v), 1) for v in self.outdoor_panel_joint_rad]
        self.get_logger().info(f'{tag}: moving to outdoor_panel joints (deg)={degs}')
        ok, _ = self._move_joints(self.outdoor_panel_joint_rad, start_joint_state=self._current_joint_state)
        return ok

    def _offset_target_xyz(self, target: Tuple[float, float, float], scene: str) -> Tuple[float, float, float]:
        scene_low = str(scene).strip().lower()
        if scene_low == 'inside':
            left_offset = self.target_offset_left_inside_m
            up_offset = self.target_offset_up_inside_m
        elif scene_low == 'outside':
            left_offset = self.target_offset_left_outside_m
            up_offset = self.target_offset_up_outside_m
        else:
            left_offset = self.target_offset_left_m
            up_offset = self.target_offset_up_m
        return (
            target[0] + self.target_offset_forward_m,
            target[1] + left_offset,
            target[2] + up_offset,
        )

    def _pipeline(self, target: Tuple[float, float, float], scene: str) -> bool:
        self._align_reference_rpy_deg = None
        self._exec_diag_remaining = 3
        x, y, z = self._offset_target_xyz(target, scene)
        tz = z
        ee = self._lookup_ee_in_base()
        xe = ee[0][0] if ee is not None else float('nan')
        dx_span = (float(x) - xe) if ee is not None else float('nan')
        y_align = self._stage1_y_align_xyz(x, y, tz, ee_pose=ee)
        self.get_logger().info(
            f'target=({x:.3f},{y:.3f},{tz:.3f}) stage1=({y_align[0]:.3f},{y_align[1]:.3f},{y_align[2]:.3f}) '
            f'x_frac={self.stage1_x_travel_max_fraction:.2f} ee_x={xe:.3f} dx={dx_span:.3f}'
        )

        ik_seed = self._current_joint_state
        joints_align = self._compute_ik_stage1_orientations(y_align, joint_state_seed=ik_seed)
        if joints_align is None:
            self.get_logger().warn('stage1 IK failed (no solution in TF + euler candidates)')
            return False
        ok_align, js_after_align = self._move_joints(joints_align)
        if not ok_align:
            self.get_logger().warn('stage1 plan/execute failed')
            return False

        self._snapshot_align_rpy_for_stage2()
        ok_s2, js_s2 = self._stage2_rpy_adjust(js_after_align)
        if not ok_s2:
            return False
        js_here = js_s2 if js_s2 is not None else js_after_align

        if not self.reach_target_after_stage2:
            return True

        seed = self._ik_seed_merged(js_here)
        if self.use_fixed_tool_orientation and self._q_tool_ref_xyzw is not None:
            quat = self._q_tool_ref_xyzw
        else:
            ee_f = self._lookup_ee_in_base()
            if ee_f is None:
                self.get_logger().warn('final: no TF; skip reach')
                return True
            quat = ee_f[1]
        joints_f = self._compute_ik((x, y, tz), quat, joint_state_seed=seed)
        if joints_f is None:
            self.get_logger().warn('final position IK failed')
            return False
        ok_f, _ = self._move_joints(joints_f, start_joint_state=js_here)
        return ok_f

    def _lookup_ee_in_base(self) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
        try:
            tfm = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_link, rclpy.time.Time(), timeout=Duration(seconds=0.5)
            )
        except TransformException as e:
            self.get_logger().warn(f'TF {self.base_frame}<-{self.ee_link}: {e}')
            return None
        t = tfm.transform.translation
        r = tfm.transform.rotation
        return (
            (float(t.x), float(t.y), float(t.z)),
            (float(r.x), float(r.y), float(r.z), float(r.w)),
        )

    def _stage1_y_align_xyz(
        self,
        x_tgt: float,
        y_tgt: float,
        tz: float,
        ee_pose: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]] = None,
    ) -> Tuple[float, float, float]:
        z_align = tz + max(0.0, self.y_align_height_above_m)
        if not self.stage1_enable:
            return (x_tgt - max(0.0, self.y_align_backoff_m), y_tgt, z_align)
        ee = ee_pose if ee_pose is not None else self._lookup_ee_in_base()
        if ee is None:
            return (x_tgt - max(0.0, self.y_align_backoff_m), y_tgt, z_align)
        xe, _, _ = ee[0]
        f = max(0.0, min(1.0, self.stage1_x_travel_max_fraction))
        return (xe + f * (float(x_tgt) - xe), y_tgt, z_align)

    def _snapshot_align_rpy_for_stage2(self) -> None:
        ee = self._lookup_ee_in_base()
        if ee is None:
            self._align_reference_rpy_deg = None
            return
        self._align_reference_rpy_deg = tuple(
            float(v) for v in R.from_quat(ee[1]).as_euler('xyz', degrees=True)
        )
        self.get_logger().info(f'align RPY (xyz deg) for stage2: {self._align_reference_rpy_deg}')

    def _stage2_center_rpy_deg(self) -> Optional[Tuple[float, float, float]]:
        """Prefer taught ref vs stage1 snapshot depending on stage2_prefer_align_snapshot_rpy."""
        if self.stage2_prefer_align_snapshot_rpy and self._align_reference_rpy_deg is not None:
            return self._align_reference_rpy_deg
        if self.stage2_ref_rpy_deg is not None:
            return self.stage2_ref_rpy_deg
        return self._align_reference_rpy_deg

    def _euler_deg_to_quat_xyzw(self, r: float, p: float, y: float, seq: str) -> Tuple[float, float, float, float]:
        q = R.from_euler(seq, [r, p, y], degrees=True).as_quat()
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

    def _rpy_offset_values(self, half: float, step: float) -> List[float]:
        step = max(float(step), 0.5)
        if half <= 0:
            return [0.0]
        h = float(half)
        out: List[float] = []
        v = -h
        while v < h - 1e-9:
            out.append(round(v, 6))
            v += step
        out.append(round(h, 6))
        if 0.0 not in out:
            out.append(0.0)
        return sorted(set(out))

    def _quat_grid_around_rpy(
        self, r0: float, p0: float, y0: float, half_deg: float, step_deg: float, seq: str
    ) -> List[Tuple[float, float, float, float]]:
        drs = self._rpy_offset_values(half_deg, step_deg)
        dps = self._rpy_offset_values(half_deg, step_deg)
        dys = self._rpy_offset_values(half_deg, step_deg)
        triples: List[Tuple[float, float, float, float]] = []
        for dr in drs:
            for dp in dps:
                for dy in dys:
                    triples.append((dr, dp, dy, abs(dr) + abs(dp) + abs(dy)))
        triples.sort(key=lambda t: t[3])
        seen = set()
        out: List[Tuple[float, float, float, float]] = []
        for dr, dp, dy, _ in triples:
            q = self._euler_deg_to_quat_xyzw(r0 + dr, p0 + dp, y0 + dy, seq)
            key = tuple(round(c, 5) for c in q)
            if key in seen:
                continue
            seen.add(key)
            out.append(q)
        return out

    def _ik_seed_merged(self, js_arm: Optional[JointState]) -> Optional[JointState]:
        if js_arm is None:
            return self._current_joint_state
        if self._current_joint_state is not None:
            return self._merge_joint_positions(self._current_joint_state, js_arm)
        return js_arm

    def _stage2_try_rpy_grid(
        self,
        center: Tuple[float, float, float],
        pos: Tuple[float, float, float],
        seq: str,
        half: float,
        step: float,
        js_after_align: Optional[JointState],
        ik_seed: Optional[JointState],
        jtol: float,
        vs: float,
        tag: str,
        prepend_exact_quat: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[bool, Optional[JointState], int, int, int]:
        """Returns (ok, end_js, n_ik_miss, n_plan_fail, n_exec_fail)."""
        seen = set()
        quats: List[Tuple[float, float, float, float]] = []
        if prepend_exact_quat is not None:
            k0 = tuple(round(c, 5) for c in prepend_exact_quat)
            if k0 not in seen:
                seen.add(k0)
                quats.append(prepend_exact_quat)
        for q in self._quat_grid_around_rpy(center[0], center[1], center[2], half, step, seq):
            k = tuple(round(c, 5) for c in q)
            if k in seen:
                continue
            seen.add(k)
            quats.append(q)
        n_ik = n_plan = n_exec = 0
        self.get_logger().info(
            f'stage2 [{tag}]: center RPY={center} ±{half:g}° ({len(quats)} quats) '
            f'at pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})'
        )
        for q in quats:
            joints = self._compute_ik(pos, q, joint_state_seed=ik_seed)
            if joints is None:
                n_ik += 1
                continue
            traj = self._plan_joint_trajectory(
                joints,
                start_joint_state=js_after_align,
                joint_tolerance=jtol,
                vel_scale_override=vs,
                acc_scale_override=vs,
            )
            if traj is None:
                n_plan += 1
                continue
            end_js = self._joint_state_from_trajectory_end(traj)
            if not self._execute_trajectory(traj):
                n_exec += 1
                continue
            self.get_logger().info(f'stage2 OK ({tag})')
            return True, end_js, n_ik, n_plan, n_exec
        return False, None, n_ik, n_plan, n_exec

    def _stage2_rpy_adjust(
        self, js_after_align: Optional[JointState]
    ) -> Tuple[bool, Optional[JointState]]:
        if not self.stage2_enable:
            return True, js_after_align
        center = self._stage2_center_rpy_deg()
        if center is None:
            self.get_logger().warn('stage2: no RPY center; skip')
            return True, js_after_align
        ee = self._lookup_ee_in_base()
        if ee is None:
            self.get_logger().warn('stage2: no TF; skip')
            return True, js_after_align
        pos = ee[0]
        cur_rpy = tuple(float(v) for v in R.from_quat(ee[1]).as_euler('xyz', degrees=True))
        self.get_logger().info(
            f'stage2: EE RPY now (xyz deg)={cur_rpy} — grid centers on taught/ref vs this may differ a lot'
        )
        seq = str(self.get_parameter('ik_euler_sequence').value or 'xyz')
        half = float(self.stage2_rpy_half_range_deg)
        step = float(self.stage2_rpy_step_deg)
        ik_seed = self._ik_seed_merged(js_after_align)
        jtol = max(0.01, float(self.stage2_joint_goal_tolerance_rad))
        vs = max(0.02, min(1.0, float(self.stage2_vel_scale)))

        prepend = self._q_tool_ref_xyzw if self.use_fixed_tool_orientation else None
        ok, js, n_ik, n_pl, n_ex = self._stage2_try_rpy_grid(
            center,
            pos,
            seq,
            half,
            step,
            js_after_align,
            ik_seed,
            jtol,
            vs,
            tag='taught/ref',
            prepend_exact_quat=prepend,
        )
        if ok:
            return True, js

        hint = (
            'IK/plan OK but every execute failed: fix ros2_control / joint_trajectory_controller '
            '(see first ExecuteTrajectory WARN with diag: first_pt_vs_/joint_states).'
            if n_ik == 0 and n_pl == 0 and n_ex > 0
            else 'often unreachable orientation or planner limits'
        )
        self.get_logger().warn(
            f'stage2 [taught/ref] failed: IK_no_solution={n_ik} plan_fail={n_pl} exec_fail={n_ex} '
            f'(at fixed pos, every candidate rejected — {hint})'
        )

        if (
            self.stage2_fallback_snapshot_on_fail
            and self._align_reference_rpy_deg is not None
            and self._align_reference_rpy_deg != center
        ):
            self.get_logger().warn(
                'stage2: retrying with stage1 snapshot RPY center (small change from current pose)'
            )
            ok2, js2, n2_ik, n2_pl, n2_ex = self._stage2_try_rpy_grid(
                self._align_reference_rpy_deg,
                pos,
                seq,
                half,
                step,
                js_after_align,
                ik_seed,
                jtol,
                vs,
                tag='fallback(snapshot)',
                prepend_exact_quat=None,
            )
            if ok2:
                return True, js2
            self.get_logger().warn(
                f'stage2 [fallback] failed: IK={n2_ik} plan={n2_pl} exec={n2_ex}'
            )

        return False, None

    def _euler_seq(self) -> str:
        try:
            return str(self.get_parameter('ik_euler_sequence').value or 'xyz')
        except Exception:
            return 'xyz'

    def _compute_ik_stage1_orientations(
        self,
        pos: Tuple[float, float, float],
        joint_state_seed: Optional[JointState] = None,
    ) -> Optional[List[float]]:
        """Fixed q_ref first (optional), then TF, then euler grid."""
        seq = self._euler_seq()
        tried = set()
        if self.use_fixed_tool_orientation and self._q_tool_ref_xyzw is not None:
            q = self._q_tool_ref_xyzw
            tried.add(tuple(round(c, 5) for c in q))
            j = self._compute_ik(pos, q, joint_state_seed=joint_state_seed)
            if j is not None:
                return j
        if self.stage1_try_tf_orientation_first:
            ee = self._lookup_ee_in_base()
            if ee is not None:
                q = ee[1]
                key = tuple(round(c, 5) for c in q)
                if key not in tried:
                    tried.add(key)
                    j = self._compute_ik(pos, q, joint_state_seed=joint_state_seed)
                    if j is not None:
                        return j
        for r, p, y in _IK_POS_EULER_DEG:
            q = self._euler_deg_to_quat_xyzw(r, p, y, seq)
            key = tuple(round(c, 5) for c in q)
            if key in tried:
                continue
            tried.add(key)
            j = self._compute_ik(pos, q, joint_state_seed=joint_state_seed)
            if j is not None:
                return j
        return None

    def _compute_ik(
        self, pos: Tuple[float, float, float], quat_xyzw: Tuple[float, float, float, float],
        joint_state_seed: Optional[JointState] = None,
    ) -> Optional[List[float]]:
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.planning_group
        req.ik_request.ik_link_name = self.ee_link
        req.ik_request.avoid_collisions = False
        try:
            req.ik_request.attempts = int(max(1, self.get_parameter('ik_attempts').value))
        except Exception:
            pass
        t = float(self.get_parameter('ik_timeout_sec').value)
        req.ik_request.timeout.sec = int(max(0.0, t))
        req.ik_request.timeout.nanosec = int((max(0.0, t) - int(max(0.0, t))) * 1e9)
        seed = joint_state_seed if joint_state_seed is not None else self._current_joint_state
        if seed is not None:
            req.ik_request.robot_state.joint_state = seed
        ps = PoseStamped()
        ps.header.frame_id = self.base_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(pos[0])
        ps.pose.position.y = float(pos[1])
        ps.pose.position.z = float(pos[2])
        ps.pose.orientation.x = float(quat_xyzw[0])
        ps.pose.orientation.y = float(quat_xyzw[1])
        ps.pose.orientation.z = float(quat_xyzw[2])
        ps.pose.orientation.w = float(quat_xyzw[3])
        req.ik_request.pose_stamped = ps
        fut = self.ik_client.call_async(req)
        deadline = time.time() + 3.0
        while rclpy.ok() and not fut.done():
            if time.time() > deadline:
                return None
            time.sleep(0.01)
        res = fut.result()
        if res is None or res.error_code.val != 1:
            return None
        joints: List[float] = []
        for jn in self.arm_joint_names:
            if jn not in res.solution.joint_state.name:
                return None
            idx = res.solution.joint_state.name.index(jn)
            joints.append(float(res.solution.joint_state.position[idx]))
        return joints

    def _joint_state_from_trajectory_end(self, robot_traj: RobotTrajectory) -> Optional[JointState]:
        jt = robot_traj.joint_trajectory
        if not jt.joint_names or not jt.points:
            return None
        out = JointState()
        out.name = list(jt.joint_names)
        out.position = [float(p) for p in jt.points[-1].positions]
        return out

    def _joint_short_name(self, name: str) -> str:
        return name.split('/')[-1]

    def _override_position_map(self, override: JointState) -> dict:
        o = {}
        for n, p in zip(override.name, override.position):
            o[n] = float(p)
            o[self._joint_short_name(n)] = float(p)
        return o

    def _merge_joint_positions(self, base: JointState, override: JointState) -> JointState:
        o = self._override_position_map(override)
        out = JointState()
        out.name = list(base.name)
        merged = []
        for n, p in zip(base.name, base.position):
            v = o.get(n)
            if v is None:
                v = o.get(self._joint_short_name(n))
            merged.append(float(v) if v is not None else float(p))
        out.position = merged
        return out

    def _move_joints(
        self, joint_positions: List[float], start_joint_state: Optional[JointState] = None
    ) -> Tuple[bool, Optional[JointState]]:
        traj = self._plan_joint_trajectory(joint_positions, start_joint_state=start_joint_state)
        if traj is None:
            return False, None
        end_js = self._joint_state_from_trajectory_end(traj)
        if not self._execute_trajectory(traj):
            return False, None
        return True, end_js

    def _plan_joint_trajectory(
        self,
        joint_positions: List[float],
        start_joint_state: Optional[JointState] = None,
        joint_tolerance: float = 0.01,
        vel_scale_override: Optional[float] = None,
        acc_scale_override: Optional[float] = None,
    ):
        req = GetMotionPlan.Request()
        mpr = req.motion_plan_request
        mpr.group_name = self.planning_group
        mpr.num_planning_attempts = int(max(1, self.get_parameter('attempts').value))
        mpr.allowed_planning_time = float(max(0.5, self.get_parameter('planning_time_sec').value))
        vs = (
            float(vel_scale_override)
            if vel_scale_override is not None
            else float(self.get_parameter('vel_scale').value)
        )
        ac = (
            float(acc_scale_override)
            if acc_scale_override is not None
            else float(self.get_parameter('acc_scale').value)
        )
        mpr.max_velocity_scaling_factor = float(max(0.0, min(1.0, vs)))
        mpr.max_acceleration_scaling_factor = float(max(0.0, min(1.0, ac)))
        # Prefer live /joint_states: planned trajectory end (e.g. after stage1) can differ
        # from hardware by a few hundredths of a rad; joint_trajectory_controller then
        # often returns CONTROL_FAILED if the first waypoint does not match state.
        start_js = self._current_joint_state if self._current_joint_state is not None else start_joint_state
        if start_js is not None:
            mpr.start_state.is_diff = False
            mpr.start_state.joint_state = start_js
        else:
            mpr.start_state.is_diff = True
        tol = max(1e-4, float(joint_tolerance))
        goal = Constraints()
        for i, jn in enumerate(self.arm_joint_names):
            jc = JointConstraint()
            jc.joint_name = jn
            jc.position = float(joint_positions[i])
            jc.tolerance_above = tol
            jc.tolerance_below = tol
            jc.weight = 1.0
            goal.joint_constraints.append(jc)
        mpr.goal_constraints.append(goal)
        fut = self.plan_client.call_async(req)
        deadline = time.time() + mpr.allowed_planning_time + 2.0
        while rclpy.ok() and not fut.done():
            if time.time() > deadline:
                self.get_logger().error('Joint planning timeout')
                return None
            time.sleep(0.01)
        res = fut.result()
        if res is None or res.motion_plan_response.error_code.val != 1:
            return None
        return res.motion_plan_response.trajectory

    def _diag_traj_first_point_vs_joint_states(self, trajectory: RobotTrajectory) -> str:
        """Help debug CONTROL_FAILED: first waypoint vs live /joint_states (path tolerance / wrong names)."""
        jt = getattr(trajectory, 'joint_trajectory', None)
        if jt is None or not jt.joint_names or not jt.points:
            return ' | diag: empty joint_trajectory'
        p0 = jt.points[0]
        if len(p0.positions) != len(jt.joint_names):
            return ' | diag: len(positions)!=len(joint_names)'
        js = self._current_joint_state
        if js is None or not js.name:
            return ' | diag: no /joint_states'
        pos_map = dict(zip(js.name, js.position))
        deltas: List[str] = []
        max_d = 0.0
        for jn, q in zip(jt.joint_names, p0.positions):
            if jn not in pos_map:
                deltas.append(f'{jn}:missing_in_joint_states')
                continue
            d = abs(float(q) - float(pos_map[jn]))
            max_d = max(max_d, d)
            deltas.append(f'{jn}:{d:.4f}')
        missing = [jn for jn in self.arm_joint_names if jn not in jt.joint_names]
        extra = [jn for jn in jt.joint_names if jn not in set(self.arm_joint_names)]
        name_note = ''
        if missing or extra:
            name_note = f' names_missing_in_traj={missing!s} extra_in_traj={extra!s}'
        return f' | diag: first_pt_vs_/joint_states max_delta_rad={max_d:.4f}{name_note} [' + ','.join(deltas) + ']'

    def _execute_trajectory(self, trajectory: RobotTrajectory) -> bool:
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        send_fut = self.exec_client.send_goal_async(goal)
        while rclpy.ok() and not send_fut.done():
            time.sleep(0.01)
        gh = send_fut.result()
        if gh is None or not gh.accepted:
            if self._exec_diag_remaining > 0:
                self._exec_diag_remaining -= 1
                acc = getattr(gh, 'accepted', None) if gh is not None else None
                self.get_logger().warn(
                    f'ExecuteTrajectory: goal not accepted (gh_exists={gh is not None}, accepted={acc}). '
                    'Check move_group / trajectory_controller is running and not busy.'
                )
            return False
        res_fut = gh.get_result_async()
        while rclpy.ok() and not res_fut.done():
            time.sleep(0.01)
        res = res_fut.result()
        ok = res is not None and res.result.error_code.val == 1
        if not ok and self._exec_diag_remaining > 0:
            first_exec_fail_line = self._exec_diag_remaining == 3
            self._exec_diag_remaining -= 1
            ec = int(res.result.error_code.val) if res is not None and res.result else -1
            name = _MOVEIT_ERR_NAME.get(ec, '?')
            extra = ''
            try:
                if res is not None and res.result.message:
                    extra = f' msg={res.result.message!r}'
            except Exception:
                pass
            if res is not None and res.result is not None:
                for attr in ('trajectory_error_string', 'error_string'):
                    if hasattr(res.result, attr):
                        try:
                            s = getattr(res.result, attr)
                            if s:
                                extra += f' {attr}={s!r}'
                        except Exception:
                            pass
            if ec == -4 and first_exec_fail_line:
                extra += self._diag_traj_first_point_vs_joint_states(trajectory)
            self.get_logger().warn(
                f'ExecuteTrajectory: error_code.val={ec} ({name}){extra}. '
                '-4 CONTROL_FAILED: trajectory reached controller but execution failed '
                '(ros2_control / joint_trajectory_controller: limits, path tolerance, estop, '
                'invalid goal, or controller not active).'
            )
        return ok


def main(args=None):
    rclpy.init(args=args)
    node = MoveToBasePose()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()





