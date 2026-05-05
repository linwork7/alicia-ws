#!/usr/bin/env python3
"""Single-stage Y-align: first move only."""

import math
import time

from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from move_to_base_pose import MoveToBasePose


class MoveToBasePoseYAlign(MoveToBasePose):
    def __init__(self):
        super().__init__()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.arm_action_client = None
        self._arm_action_name = None
        self.get_logger().info('Using single-stage mode: y-align only')

    def _declare_if_absent(self, name, default_value):
        if not self.has_parameter(name):
            self.declare_parameter(name, default_value)

    def _declare_untyped_if_absent(self, name):
        """Declare parameter without a fixed type (accept int/float overrides)."""
        if not self.has_parameter(name):
            self.declare_parameter(name, descriptor=ParameterDescriptor(dynamic_typing=True))

    def _joint_positions_from_state(self, state):
        """Extract joint positions list from JointState-like object."""
        if state is None:
            return None
        if isinstance(state, (list, tuple)):
            return [float(v) for v in state]
        pos = getattr(state, 'position', None)
        if pos is not None:
            return [float(v) for v in pos]
        return None

    def _ensure_arm_action_client(self):
        if self.arm_action_client is None or self._arm_action_name != self.arm_follow_action:
            self.arm_action_client = ActionClient(
                self, FollowJointTrajectory, self.arm_follow_action
            )
            self._arm_action_name = self.arm_follow_action

    def _move_arm_direct(self, joint_positions, duration_sec):
        """Directly command joints via FollowJointTrajectory (no MoveIt planning)."""
        self._ensure_arm_action_client()
        if not self.arm_action_client.wait_for_server(timeout_sec=1.0):
            self.get_logger().error(f'Arm action server not available: {self.arm_follow_action}')
            return False

        goal_msg = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = list(self.arm_joint_names)

        pt = JointTrajectoryPoint()
        pt.positions = list(joint_positions)
        pt.time_from_start = Duration(seconds=duration_sec).to_msg()
        traj.points.append(pt)
        goal_msg.trajectory = traj

        self.get_logger().info(f'  direct FollowJointTrajectory: duration={duration_sec:.2f}s')
        send_future = self.arm_action_client.send_goal_async(goal_msg)

        t0 = time.time()
        while not send_future.done():
            time.sleep(0.02)
            if time.time() - t0 > 3.0:
                self.get_logger().error('  direct execute: timeout waiting goal acceptance')
                return False

        goal_handle = send_future.result()
        if not goal_handle.accepted:
            self.get_logger().error('  direct execute: goal rejected')
            return False

        result_future = goal_handle.get_result_async()
        t0 = time.time()
        timeout_sec = duration_sec + 5.0
        while not result_future.done():
            time.sleep(0.02)
            if time.time() - t0 > timeout_sec:
                self.get_logger().error('  direct execute: timeout waiting result')
                return False

        result = result_future.result()
        if getattr(result.result, 'error_code', 0) == 0:
            self.get_logger().info('  direct execute: completed')
            return True
        self.get_logger().error(f'  direct execute: failed error_code={result.result.error_code}')
        return False

    def _declare_params(self):
        super()._declare_params()
        self._declare_if_absent('y_align_height_above_m', 0.03)
        self._declare_if_absent('y_align_x_motion_ratio', 0.25)
        self._declare_if_absent('second_stage_x_motion_ratio', 0.25)
        # Stage 3: direct joint override (avoid IK orientation failures).
        self._declare_if_absent('enable_joint5_override_after_stage2', True)
        # Declare untyped to accept both -35 and -35.0 overrides.
        self._declare_untyped_if_absent('joint5_target_deg')
        self._declare_if_absent('joint5_name', 'Joint5')
        self._declare_if_absent('joint_override_min_delta_deg', 1.0)
        self._declare_if_absent('arm_follow_action', '/Alicia_controller/follow_joint_trajectory')
        self._declare_if_absent('arm_direct_duration_sec', 1.5)
        # Stage 4: move to final target position.
        self._declare_if_absent('enable_final_target_after_stage3', True)
        self._declare_if_absent('final_target_z_try_offsets_m', [0.0, 0.02])
        self._declare_if_absent('y_align_use_current_base_x', True)
        self._declare_if_absent('base_frame', 'base_link')
        self._declare_if_absent('ee_frame', 'gripper_center')
        self._declare_if_absent('tf_lookup_timeout_s', 0.2)
        # Fallback when current base_x cannot be read.
        self._declare_if_absent('y_align_fallback_total_x_gap_m', 0.15)
        # +1 means x - gap, -1 means x + gap.
        self._declare_if_absent('x_backoff_sign', -1.0)

    def _load_params(self):
        super()._load_params()
        self.y_align_height_above_m = float(self.get_parameter('y_align_height_above_m').value)
        self.y_align_x_motion_ratio = max(0.0, min(1.0, float(self.get_parameter('y_align_x_motion_ratio').value)))
        self.second_stage_x_motion_ratio = max(
            0.0, min(1.0, float(self.get_parameter('second_stage_x_motion_ratio').value))
        )
        self.enable_joint5_override_after_stage2 = bool(
            self.get_parameter('enable_joint5_override_after_stage2').value
        )
        joint5_raw = self.get_parameter('joint5_target_deg').value
        self.joint5_target_deg = float(joint5_raw) if joint5_raw is not None else -35.0
        self.joint5_name = str(self.get_parameter('joint5_name').value)
        self.joint_override_min_delta_deg = max(
            0.0, float(self.get_parameter('joint_override_min_delta_deg').value)
        )
        self.arm_follow_action = str(self.get_parameter('arm_follow_action').value)
        self.arm_direct_duration_sec = max(
            0.2, float(self.get_parameter('arm_direct_duration_sec').value)
        )
        self.enable_final_target_after_stage3 = bool(
            self.get_parameter('enable_final_target_after_stage3').value
        )
        self.final_target_z_try_offsets_m = [
            float(v) for v in list(self.get_parameter('final_target_z_try_offsets_m').value)
        ]
        self.y_align_use_current_base_x = bool(self.get_parameter('y_align_use_current_base_x').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.ee_frame = str(self.get_parameter('ee_frame').value)
        self.tf_lookup_timeout_s = max(0.0, float(self.get_parameter('tf_lookup_timeout_s').value))
        self.y_align_fallback_total_x_gap_m = max(
            0.0, float(self.get_parameter('y_align_fallback_total_x_gap_m').value)
        )
        sign_raw = float(self.get_parameter('x_backoff_sign').value)
        self.x_backoff_sign = 1.0 if sign_raw >= 0.0 else -1.0

    def _extract_x_from_pose_like(self, pose_like):
        if pose_like is None:
            return None
        if hasattr(pose_like, 'pose'):
            pose_like = pose_like.pose
        if hasattr(pose_like, 'position') and hasattr(pose_like.position, 'x'):
            return float(pose_like.position.x)
        if isinstance(pose_like, (list, tuple)) and len(pose_like) >= 1:
            return float(pose_like[0])
        return None

    def _get_current_base_x_from_tf(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.ee_frame,
                Time(),
                timeout=Duration(seconds=self.tf_lookup_timeout_s),
            )
            return float(tf.transform.translation.x)
        except TransformException as exc:
            self.get_logger().warn(
                f'TF lookup failed ({self.base_frame}->{self.ee_frame}): {exc}'
            )
            return None

    def _get_current_base_x(self):
        """Read current end-effector x in base frame (TF first)."""
        x_tf = self._get_current_base_x_from_tf()
        if x_tf is not None:
            return x_tf
        # Fallback to potential base-class helpers if TF is not available.
        for name in ('_get_current_ee_pose', '_get_current_pose', '_get_ee_pose'):
            fn = getattr(self, name, None)
            if callable(fn):
                try:
                    x = self._extract_x_from_pose_like(fn())
                    if x is not None:
                        return x
                except Exception:
                    pass
        return None

    def _get_current_ee_quat_xyzw(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.ee_frame,
                Time(),
                timeout=Duration(seconds=self.tf_lookup_timeout_s),
            )
            r = tf.transform.rotation
            return (float(r.x), float(r.y), float(r.z), float(r.w))
        except TransformException:
            return None

    def _move_via_pregrasp_cartesian(self, target):
        """Two-stage path: Y-align half, then same-height half."""
        x, y, z = self._offset_target_xyz(target)
        current_x = self._get_current_base_x() if self.y_align_use_current_base_x else None
        if current_x is None:
            current_x = x - self.x_backoff_sign * self.y_align_fallback_total_x_gap_m
            self.get_logger().warn(
                'Current base_x unavailable; using fallback base_x '
                f'from target: current_x={current_x:.3f} (gap={self.y_align_fallback_total_x_gap_m:.3f})'
            )

        for dz in (self.target_z_offsets or [0.0]):
            tz = z + dz
            y_align_x = current_x + (x - current_x) * self.y_align_x_motion_ratio
            y_align = (y_align_x, y, tz + max(0.0, self.y_align_height_above_m))
            x_step = abs(y_align_x - current_x)
            x_total = abs(x - current_x)
            self.get_logger().info(
                f'Stage1 y-align: current_x={current_x:.3f} target_x={x:.3f} '
                f'ratio={self.y_align_x_motion_ratio:.3f} x_step={x_step:.3f}/{x_total:.3f} '
                f'pose=({y_align[0]:.3f},{y_align[1]:.3f},{y_align[2]:.3f})'
            )
            joints_align = self._compute_ik_with_candidates(y_align)
            if joints_align is None:
                self.get_logger().warn('  y-align IK failed')
                continue
            ok_align, _ = self._move_joints(joints_align)
            if not ok_align:
                self.get_logger().warn('  y-align joint plan/execute failed')
                continue

            # Stage 2: same Y and target Z, move half of remaining X distance.
            second_x = y_align_x + (x - y_align_x) * self.second_stage_x_motion_ratio
            second_pose = (second_x, y, tz)
            remain_after_stage1 = abs(x - y_align_x)
            second_step = abs(second_x - y_align_x)
            self.get_logger().info(
                f'Stage2 same-height: ratio={self.second_stage_x_motion_ratio:.3f} '
                f'x_step={second_step:.3f}/{remain_after_stage1:.3f} '
                f'pose=({second_pose[0]:.3f},{second_pose[1]:.3f},{second_pose[2]:.3f})'
            )
            joints_second = self._compute_ik_with_candidates(second_pose)
            if joints_second is None:
                self.get_logger().warn('  second-stage IK failed')
                continue
            ok_second, js_after_second = self._move_joints(joints_second)
            if ok_second:
                if not self.enable_joint5_override_after_stage2:
                    if self.enable_final_target_after_stage3:
                        return self._move_stage4_to_target(x, y, tz, start_joint_state=None)
                    return True

                joint_positions = self._joint_positions_from_state(js_after_second)
                if joint_positions is None:
                    self.get_logger().warn('  joint override requires joint state from stage2')
                    return False

                try:
                    idx5 = list(self.arm_joint_names).index(self.joint5_name)
                except Exception:
                    self.get_logger().warn(
                        f'  joint override failed: joint5_name={self.joint5_name} not in arm_joint_names'
                    )
                    return False

                joints_cmd = list(joint_positions)
                target_rad = math.radians(self.joint5_target_deg)
                cur_rad = float(joints_cmd[idx5])
                delta_deg = abs(math.degrees(target_rad - cur_rad))
                self.get_logger().info(
                    f'  joint override: {self.joint5_name} {math.degrees(cur_rad):.1f}deg -> {self.joint5_target_deg:.1f}deg '
                    f'(delta={delta_deg:.1f}deg)'
                )
                if delta_deg < self.joint_override_min_delta_deg:
                    self.get_logger().warn('  joint override delta too small; skip')
                    if self.enable_final_target_after_stage3:
                        return self._move_stage4_to_target(x, y, tz, start_joint_state=None)
                    return True
                joints_cmd[idx5] = target_rad
                ok_j = self._move_arm_direct(joints_cmd, duration_sec=self.arm_direct_duration_sec)
                if ok_j:
                    if self.enable_final_target_after_stage3:
                        return self._move_stage4_to_target(x, y, tz, start_joint_state=None)
                    return True
                self.get_logger().warn('  joint override direct execute failed')
                return False
            self.get_logger().warn('  second-stage joint plan/execute failed')
        return False

    def _move_stage4_to_target(self, x, y, tz, start_joint_state=None):
        """Stage 4: pure position move to final target."""
        self.get_logger().info('Stage4 final target: moving to target position')
        for z_off in self.final_target_z_try_offsets_m:
            z_try = tz + z_off
            pose_try = (x, y, z_try)
            self.get_logger().info(
                f'  final candidate: pose=({pose_try[0]:.3f},{pose_try[1]:.3f},{pose_try[2]:.3f}) z_off={z_off:+.3f}'
            )
            joints_t = self._compute_ik_with_candidates(pose_try)
            if joints_t is None:
                self.get_logger().warn('    final target IK failed')
                continue
            ok_t, js_after_t = self._move_joints(joints_t, start_joint_state=start_joint_state)
            if not ok_t:
                self.get_logger().warn('    final target joint plan/execute failed')
                continue
            if abs(z_off) < 1e-6:
                return True
            # If we reached a lifted point, do one more step down to exact target.
            joints_exact = self._compute_ik_with_candidates((x, y, tz))
            if joints_exact is None:
                self.get_logger().warn('    final descend IK failed from lifted point')
                continue
            ok_exact, _ = self._move_joints(joints_exact, start_joint_state=js_after_t)
            if ok_exact:
                return True
            self.get_logger().warn('    final descend joint plan/execute failed')
        return False

    def _compute_ik_with_orientation(self, xyz, quat_xyzw):
        x, y, z = xyz
        qx, qy, qz, qw = quat_xyzw
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = z
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        for target in (
            pose,
            {'position': (x, y, z), 'orientation': (qx, qy, qz, qw)},
            {'xyz': (x, y, z), 'quat': (qx, qy, qz, qw)},
        ):
            try:
                joints = self._compute_ik_with_candidates(target)
                if joints is not None:
                    return joints
            except Exception:
                continue
        return None

    def _max_joint_delta(self, target_joints, current_joints):
        try:
            n = min(len(target_joints), len(current_joints))
            if n <= 0:
                return 0.0
            return max(abs(float(target_joints[i]) - float(current_joints[i])) for i in range(n))
        except Exception:
            return 0.0

    # (removed yaw-face helpers; stage3 now uses direct joint override)


def main(args=None):
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init(args=args)
    node = MoveToBasePoseYAlign()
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

