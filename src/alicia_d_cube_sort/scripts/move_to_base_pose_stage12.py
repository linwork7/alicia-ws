#!/usr/bin/env python3
"""Stage1+2 same as move_to_base_pose_y_align; Stage3: step Joint5 +10deg until vision stable.

When targets_from_buttons_info_only is true (default), Cartesian goals use only JSON base_pose from
/vision/buttons_info — not the pose resolved inside move_to_base_pose.py (e.g. PoseArray / mode=all).
Use vision_target_label, or the command token from /move_to_base_cmd (e.g. data: '3' -> cls '3') when
use_cmd_token_for_buttons_info_cls is true; otherwise highest-confidence detection.
"""

import copy
import json
import math
import threading
import time
from collections import deque

from control_msgs.action import FollowJointTrajectory
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from move_to_base_pose import MoveToBasePose


class MoveToBasePoseStage12(MoveToBasePose):
    def __init__(self):
        self._vision_lock = threading.Lock()
        self._center_history = deque(maxlen=32)
        self._latest_base_pose_by_label = {}
        self._latest_best_base_pose = None
        self._latest_best_cls = ''
        self._buttons_info_topic = None
        self.sub_buttons_info = None
        self._last_cmd_token = None
        super().__init__()
        self._suppress_base_command_target_log_line()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.arm_action_client = None
        self._arm_action_name = None
        self._ensure_buttons_info_sub()
        self.get_logger().info(
            'stage12: Stage1+2 (y_align) + Stage3 Joint5 sweep until vision stable'
        )

    def _suppress_base_command_target_log_line(self):
        """Hide move_to_base_pose.py line 'Command mode=... target=...' (misleading when using buttons_info)."""
        if not getattr(self, 'targets_from_buttons_info_only', False):
            return
        lg = self.get_logger()
        if getattr(lg, '_stage12_filtered_cmd_target_log', False):
            return
        orig_info = lg.info

        def info_filtered(msg, *args, **kwargs):
            if args or kwargs:
                try:
                    text = msg % args if isinstance(msg, str) else str(msg)
                except Exception:
                    text = str(msg)
            else:
                text = msg if isinstance(msg, str) else str(msg)
            if 'Command mode=' in text and 'target=' in text:
                return None
            return orig_info(msg, *args, **kwargs)

        lg.info = info_filtered
        lg._stage12_filtered_cmd_target_log = True

    def _declare_if_absent(self, name, default_value):
        if not self.has_parameter(name):
            self.declare_parameter(name, default_value)

    def _declare_untyped_if_absent(self, name):
        if not self.has_parameter(name):
            self.declare_parameter(name, descriptor=ParameterDescriptor(dynamic_typing=True))

    def _declare_params(self):
        super()._declare_params()
        self._declare_if_absent('y_align_height_above_m', 0.03)
        self._declare_if_absent('y_align_x_motion_ratio', 0.25)
        self._declare_if_absent('second_stage_x_motion_ratio', 0.25)
        self._declare_if_absent('y_align_use_current_base_x', True)
        self._declare_if_absent('base_frame', 'base_link')
        self._declare_if_absent('ee_frame', 'gripper_center')
        self._declare_if_absent('tf_lookup_timeout_s', 0.2)
        self._declare_if_absent('y_align_fallback_total_x_gap_m', 0.15)
        self._declare_if_absent('x_backoff_sign', -1.0)
        # Stage3
        self._declare_if_absent('enable_stage3', True)
        self._declare_if_absent('buttons_info_topic', '/vision/buttons_info')
        self._declare_untyped_if_absent('vision_target_label')
        # True: Stage1/2 xyz only from /vision/buttons_info base_pose (ignore move_to_base_pose target).
        self._declare_if_absent('targets_from_buttons_info_only', True)
        # Match detection cls to the last /move_to_base_cmd token (e.g. '3' -> cls "3").
        self._declare_if_absent('use_cmd_token_for_buttons_info_cls', True)
        self._declare_if_absent('joint5_name', 'Joint5')
        self._declare_if_absent('stage3_joint5_step_deg', 10.0)
        self._declare_if_absent('stage3_joint5_min_deg', -120.0)
        self._declare_if_absent('stage3_joint5_max_deg', 120.0)
        self._declare_if_absent('stage3_max_steps', 40)
        self._declare_if_absent('stage3_stable_px_tol', 4.0)
        self._declare_if_absent('stage3_stable_frames', 4)
        self._declare_if_absent('stage3_min_conf', 0.35)
        self._declare_if_absent('stage3_loop_sleep_s', 0.12)
        self._declare_if_absent('stage3_settle_after_step_s', 0.2)
        self._declare_if_absent('arm_follow_action', '/Alicia_controller/follow_joint_trajectory')
        self._declare_if_absent('arm_direct_duration_sec', 0.8)

    def _load_params(self):
        super()._load_params()
        self.y_align_height_above_m = float(self.get_parameter('y_align_height_above_m').value)
        self.y_align_x_motion_ratio = max(
            0.0, min(1.0, float(self.get_parameter('y_align_x_motion_ratio').value))
        )
        self.second_stage_x_motion_ratio = max(
            0.0, min(1.0, float(self.get_parameter('second_stage_x_motion_ratio').value))
        )
        self.y_align_use_current_base_x = bool(self.get_parameter('y_align_use_current_base_x').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.ee_frame = str(self.get_parameter('ee_frame').value)
        self.tf_lookup_timeout_s = max(0.0, float(self.get_parameter('tf_lookup_timeout_s').value))
        self.y_align_fallback_total_x_gap_m = max(
            0.0, float(self.get_parameter('y_align_fallback_total_x_gap_m').value)
        )
        sign_raw = float(self.get_parameter('x_backoff_sign').value)
        self.x_backoff_sign = 1.0 if sign_raw >= 0.0 else -1.0

        self.enable_stage3 = bool(self.get_parameter('enable_stage3').value)
        self.buttons_info_topic = str(self.get_parameter('buttons_info_topic').value)
        label_raw = self.get_parameter('vision_target_label').value
        self.vision_target_label = str(label_raw).strip() if label_raw is not None else ''
        self.targets_from_buttons_info_only = bool(
            self.get_parameter('targets_from_buttons_info_only').value
        )
        self.use_cmd_token_for_buttons_info_cls = bool(
            self.get_parameter('use_cmd_token_for_buttons_info_cls').value
        )
        self.joint5_name = str(self.get_parameter('joint5_name').value)
        self.stage3_joint5_step_deg = float(self.get_parameter('stage3_joint5_step_deg').value)
        self.stage3_joint5_min_deg = float(self.get_parameter('stage3_joint5_min_deg').value)
        self.stage3_joint5_max_deg = float(self.get_parameter('stage3_joint5_max_deg').value)
        self.stage3_max_steps = max(1, int(self.get_parameter('stage3_max_steps').value))
        self.stage3_stable_px_tol = max(0.5, float(self.get_parameter('stage3_stable_px_tol').value))
        self.stage3_stable_frames = max(2, int(self.get_parameter('stage3_stable_frames').value))
        self.stage3_min_conf = max(0.0, float(self.get_parameter('stage3_min_conf').value))
        self.stage3_loop_sleep_s = max(0.0, float(self.get_parameter('stage3_loop_sleep_s').value))
        self.stage3_settle_after_step_s = max(0.0, float(self.get_parameter('stage3_settle_after_step_s').value))
        self.arm_follow_action = str(self.get_parameter('arm_follow_action').value)
        self.arm_direct_duration_sec = max(0.2, float(self.get_parameter('arm_direct_duration_sec').value))
        self._ensure_buttons_info_sub()

    def _parse_cmd_line(self, raw):
        """Remember command token (e.g. '3') for matching buttons_info cls."""
        line = (raw or '').strip()
        parsed = super()._parse_cmd_line(raw)
        tok = None
        if isinstance(parsed, (tuple, list)) and len(parsed) >= 2 and parsed[1] is not None:
            tok = str(parsed[1]).strip()
        if not tok and line and len(line.split()) == 1 and line.lower() not in ('all', 'full'):
            tok = line
        self._last_cmd_token = tok
        return parsed

    def _pose_for_cls(self, by_lbl, cls):
        if not cls:
            return None
        if cls in by_lbl:
            return by_lbl[cls]
        c = str(cls).strip()
        for k, v in by_lbl.items():
            if str(k).strip() == c:
                return v
        return None

    def _ensure_buttons_info_sub(self):
        topic = getattr(self, 'buttons_info_topic', '/vision/buttons_info')
        if self.sub_buttons_info is not None and self._buttons_info_topic == topic:
            return
        self.sub_buttons_info = self.create_subscription(
            String, topic, self._on_buttons_info, 10
        )
        self._buttons_info_topic = topic
        self.get_logger().info(f'Stage3 vision: subscribe {topic}')

    def _on_buttons_info(self, msg: String):
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        dets = data.get('detections', []) or []
        if not dets:
            return
        best_pose = {}
        best_any = None  # (conf, (x,y,z), cls)
        for d in dets:
            cls = str(d.get('cls', '')).strip()
            if not cls:
                continue
            bb = d.get('base_pose') or {}
            if not isinstance(bb, dict) or not all(k in bb for k in ('x', 'y', 'z')):
                continue
            try:
                conf = float(d.get('conf', 0.0))
                pt = (float(bb['x']), float(bb['y']), float(bb['z']))
            except (TypeError, ValueError):
                continue
            prev = best_pose.get(cls)
            if prev is None or conf > prev[0]:
                best_pose[cls] = (conf, pt)
            if best_any is None or conf > best_any[0]:
                best_any = (conf, pt, cls)
        with self._vision_lock:
            self._latest_base_pose_by_label = {k: v[1] for k, v in best_pose.items()}
            if best_any is not None:
                self._latest_best_base_pose = best_any[1]
                self._latest_best_cls = str(best_any[2])
            else:
                self._latest_best_base_pose = None
                self._latest_best_cls = ''

        cls_want = (self.vision_target_label or '').strip()
        if not cls_want and self.use_cmd_token_for_buttons_info_cls:
            cls_want = (getattr(self, '_last_cmd_token', None) or '').strip()
        det_sel = None
        if cls_want:
            by_label = [d for d in dets if str(d.get('cls', '')).strip() == cls_want]
            if by_label:
                det_sel = max(by_label, key=lambda d: float(d.get('conf', 0.0)))
        if det_sel is None:
            det_sel = max(dets, key=lambda d: float(d.get('conf', 0.0)))
        conf = float(det_sel.get('conf', 0.0))
        if conf < self.stage3_min_conf:
            return
        center_px = det_sel.get('center_px', {}) or {}
        if 'x' not in center_px or 'y' not in center_px:
            return
        try:
            u = float(center_px['x'])
            v = float(center_px['y'])
        except (TypeError, ValueError):
            return
        with self._vision_lock:
            self._center_history.append((u, v, time.time()))

    def _vision_center_stable(self):
        """True if last N samples stay within stage3_stable_px_tol (target visible and not drifting)."""
        need = self.stage3_stable_frames
        with self._vision_lock:
            if len(self._center_history) < need:
                return False
            recent = list(self._center_history)[-need:]
        us = [p[0] for p in recent]
        vs = [p[1] for p in recent]
        if max(us) - min(us) > self.stage3_stable_px_tol:
            return False
        if max(vs) - min(vs) > self.stage3_stable_px_tol:
            return False
        return True

    def _ensure_arm_action_client(self):
        if self.arm_action_client is None or self._arm_action_name != self.arm_follow_action:
            self.arm_action_client = ActionClient(
                self, FollowJointTrajectory, self.arm_follow_action
            )
            self._arm_action_name = self.arm_follow_action

    def _move_arm_direct(self, joint_positions, duration_sec):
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
        send_future = self.arm_action_client.send_goal_async(goal_msg)
        t0 = time.time()
        while not send_future.done():
            time.sleep(0.02)
            if time.time() - t0 > 3.0:
                return False
        goal_handle = send_future.result()
        if not goal_handle.accepted:
            return False
        result_future = goal_handle.get_result_async()
        t0 = time.time()
        while not result_future.done():
            time.sleep(0.02)
            if time.time() - t0 > duration_sec + 5.0:
                return False
        result = result_future.result()
        return getattr(result.result, 'error_code', 0) == 0

    def _stage3_joint5_until_vision_stable(self, joints_seed):
        """+step_deg on Joint5 each iteration, clamped; stop when image center is stable."""
        if not self.enable_stage3:
            return True
        names = list(self.arm_joint_names)
        try:
            idx5 = names.index(self.joint5_name)
        except ValueError:
            self.get_logger().warn(f'Stage3: {self.joint5_name} not in arm_joint_names')
            return False

        j_min = math.radians(self.stage3_joint5_min_deg)
        j_max = math.radians(self.stage3_joint5_max_deg)
        step = math.radians(self.stage3_joint5_step_deg)
        joints = list(joints_seed)

        with self._vision_lock:
            self._center_history.clear()

        if self._vision_center_stable():
            self.get_logger().info('Stage3: vision already stable before sweep')
            return True

        for k in range(self.stage3_max_steps):
            if self._vision_center_stable():
                self.get_logger().info(f'Stage3: vision stable after {k} Joint5 steps')
                return True

            cur = float(joints[idx5])
            nxt = cur + step
            if nxt > j_max:
                nxt = j_max
            if nxt < j_min:
                nxt = j_min
            if abs(nxt - cur) < 1e-6:
                self.get_logger().warn(
                    f'Stage3: Joint5 at limit [{self.stage3_joint5_min_deg:.0f},{self.stage3_joint5_max_deg:.0f}]deg'
                )
                return False

            joints[idx5] = nxt
            self.get_logger().info(
                f'Stage3: Joint5 {math.degrees(cur):.1f}deg -> {math.degrees(nxt):.1f}deg '
                f'(step={self.stage3_joint5_step_deg:.1f}deg)'
            )
            if not self._move_arm_direct(joints, self.arm_direct_duration_sec):
                self.get_logger().warn('Stage3: direct trajectory failed; trying MoveIt')
                ok_m, js_m = self._move_joints(joints)
                if not ok_m:
                    self.get_logger().warn('Stage3: MoveIt failed')
                    return False
                if js_m is not None:
                    pos = getattr(js_m, 'position', None)
                    if pos is not None:
                        joints = [float(x) for x in pos]
            if self.stage3_settle_after_step_s > 0.0:
                time.sleep(self.stage3_settle_after_step_s)
            if self.stage3_loop_sleep_s > 0.0:
                time.sleep(self.stage3_loop_sleep_s)

        self.get_logger().warn('Stage3: max steps reached without stable vision')
        return False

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

    def _coerce_target_position(self, target, xyz):
        bx, by, bz = xyz
        if isinstance(target, (list, tuple)) and len(target) >= 3:
            return (float(bx), float(by), float(bz))
        if hasattr(target, 'pose'):
            out = copy.deepcopy(target)
            out.pose.position.x = float(bx)
            out.pose.position.y = float(by)
            out.pose.position.z = float(bz)
            return out
        if hasattr(target, 'position') and hasattr(target.position, 'x'):
            out = copy.deepcopy(target)
            out.position.x = float(bx)
            out.position.y = float(by)
            out.position.z = float(bz)
            return out
        return (float(bx), float(by), float(bz))

    def _xyz_from_buttons_info_cache(self):
        """Pick base_pose: cmd token cls, then vision_target_label, else highest-conf."""
        param_label = (self.vision_target_label or '').strip()
        cmd_tok = (
            (getattr(self, '_last_cmd_token', None) or '').strip()
            if getattr(self, 'use_cmd_token_for_buttons_info_cls', True)
            else ''
        )
        with self._vision_lock:
            by_lbl = dict(self._latest_base_pose_by_label)
            best_pose = self._latest_best_base_pose
            best_cls = self._latest_best_cls

        primary = cmd_tok or param_label
        if primary:
            xyz = self._pose_for_cls(by_lbl, primary)
            src = f"cls={primary!r} ({'cmd' if cmd_tok else 'param'})"
            if xyz is None and best_pose is not None:
                self.get_logger().warn(
                    f'buttons_info: cls={primary!r} missing; using highest-conf cls={best_cls!r}'
                )
                xyz = best_pose
                src = f'fallback cls={best_cls!r}'
        else:
            xyz = best_pose
            src = f'highest-conf cls={best_cls!r}' if best_cls else 'highest-conf'
        if xyz is None:
            return None, ''
        return (float(xyz[0]), float(xyz[1]), float(xyz[2])), src

    def _maybe_use_detection_base_xyz(self, target):
        """When not using buttons_info-only mode: optionally overlay base_pose for a fixed label."""
        if self.targets_from_buttons_info_only:
            return target
        label = (self.vision_target_label or '').strip()
        if not label:
            return target
        with self._vision_lock:
            xyz = self._latest_base_pose_by_label.get(label)
        if xyz is None:
            return target
        self.get_logger().info(
            f'Stage1/2: hybrid — overriding with buttons_info cls={label!r} '
            f'-> ({xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f})'
        )
        return self._coerce_target_position(target, xyz)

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

    def _move_via_pregrasp_cartesian(self, target):
        """Two-stage path (y_align), then Stage3 Joint5 sweep until vision stable."""
        if self.targets_from_buttons_info_only:
            xyz, src = self._xyz_from_buttons_info_cache()
            if xyz is None:
                self.get_logger().error(
                    'targets_from_buttons_info_only: no base_pose in /vision/buttons_info yet '
                    '(need cube_detection + valid base_pose per detection).'
                )
                return False
            self.get_logger().info(
                f'Stage1/2: target from buttons_info only ({src}) -> '
                f'({xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f})'
            )
            target = xyz
        else:
            target = self._maybe_use_detection_base_xyz(target)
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
            ok_second, _ = self._move_joints(joints_second)
            if not ok_second:
                self.get_logger().warn('  second-stage joint plan/execute failed')
                continue

            return self._stage3_joint5_until_vision_stable(joints_second)

        return False


def main(args=None):
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init(args=args)
    node = MoveToBasePoseStage12()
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

