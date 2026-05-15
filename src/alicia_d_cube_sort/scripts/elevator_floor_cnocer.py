#!/usr/bin/env python3
"""
Elevator floor / side node — same behavior as elevator_floor_cnocer.py, plus:

**Runtime floor pair:** subscribe to ``floor_cmd_topic`` (default ``/elevator/floor_cmd``,
``std_msgs/String``). Payload matches ``PublishFloorCmd`` / ``ros2 topic pub``:
JSON ``{"current_floor":3,"target_floor":1}``, or ``"3 1"``, or
``current=3,target=1``. Updates both floors without restarting the node.

**Startup floors:** ``current_floor_init`` / ``target_floor_init`` default to ``-1``
(meaning unset). Any value outside ``[min_floor, max_floor]`` is treated as unset
at boot; use ``/elevator/floor_cmd`` or ``target_floor_topic`` to set floors later
(no launch ``-p`` required).

**Highest priority:** when a side’s best detected floor equals the configured
current floor *and* the visible arrow class matches the trip-required direction
(up/down), that side’s hit count is incremented on each processed frame where it
wins ``_pick_priority_open_side`` (hits need **not** be consecutive). When either
side’s count reaches ``priority_open_accum_frames`` (default 2), ``open_side``
is set and pending state is cleared. If a side has a positive count but no new
priority hit for ``priority_open_accum_timeout_sec`` (default 5 s), that side’s
count is cleared (so a lone first hit does not stay valid forever). All later
rules only run when ``open_side`` is still None.

Trip-required direction uses `_required_direction()` (unchanged): up / down /
static / unknown. The priority path applies only when required direction
is `up` or `down` (not `static` or `unknown`).
"""

import json
import os
import re
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO


class ElevatorFloorYoloPriorityOpen(Node):
    def __init__(self) -> None:
        super().__init__("elevator_floor_priority_open")
        self._declare_params()
        self._side_state: Dict[str, Dict[str, Any]] = {
            "left": {
                "last_floor": None,
                "stable_count": 0,
                "window": deque(maxlen=10),
                "at_current_hits": deque(maxlen=10),
                "arrow_hits": deque(maxlen=12),
                "dir_last_floor": None,
                "dir_last_change_ts": 0.0,
                "run_state": "unknown",
            },
            "right": {
                "last_floor": None,
                "stable_count": 0,
                "window": deque(maxlen=10),
                "at_current_hits": deque(maxlen=10),
                "arrow_hits": deque(maxlen=12),
                "dir_last_floor": None,
                "dir_last_change_ts": 0.0,
                "run_state": "unknown",
            },
        }
        self._load_params()

        if not os.path.exists(self.yolo_weights):
            raise RuntimeError(f"weights not found: {self.yolo_weights}")

        self.bridge = CvBridge()
        self.model = YOLO(self.yolo_weights)

        self._target_floor = self._coerce_init_floor(self.target_floor_init)
        self._current_floor_fixed = self._coerce_init_floor(self.current_floor_init)
        if self._current_floor_fixed is None or self._target_floor is None:
            self.get_logger().warn(
                "current/target floor unset at startup (init outside [min_floor,max_floor] or -1); "
                "publish /elevator/floor_cmd (both) or /elevator/target_floor (target only) before logic can require up/down."
            )
        self._open_side: Optional[str] = None
        self._pending_side: Optional[str] = None
        self._pending_since: float = 0.0
        self._pending_floor: Optional[int] = None
        self._candidate_window_sec: float = 1.2
        self._last_pub_time = 0.0
        self._side_split_x: Optional[float] = None
        self._priority_side_accum: Dict[str, int] = {"left": 0, "right": 0}
        self._priority_side_last_hit_ts: Dict[str, float] = {"left": 0.0, "right": 0.0}

        # Publishers
        self.pub_info = self.create_publisher(String, self.info_topic, 10)
        if self.show_image:
            self.pub_image = self.create_publisher(Image, self.output_image_topic, 10)

        # Subscriptions
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(Image, self.image_topic, self._on_image, qos)
        self.create_subscription(String, self.target_floor_topic, self._on_target_floor, 10)
        
        if self.enable_floor_cmd_sub and self.floor_cmd_topic:
            self.create_subscription(String, self.floor_cmd_topic, self._on_floor_cmd, 10)
            self.get_logger().info(
                f'Runtime floor updates: subscribe String "{self.floor_cmd_topic}" '
                '(JSON current_floor+target_floor, or "cur tgt", or current=,target=)'
            )

    def _declare_params(self) -> None:
        # self.declare_parameter("image_topic", "/image_raw")
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("output_image_topic", "/elevator/annotated_image")
        self.declare_parameter("target_floor_topic", "/elevator/target_floor")
        self.declare_parameter("floor_cmd_topic", "/elevator/floor_cmd")
        self.declare_parameter("enable_floor_cmd_sub", True)
        self.declare_parameter("info_topic", "/elevator/floor_info")
        # -1 = unset at boot; set later via /elevator/floor_cmd or target_floor_topic.
        self.declare_parameter("current_floor_init", -1)
        self.declare_parameter("target_floor_init", -1)
        self.declare_parameter("min_floor", 1)
        self.declare_parameter("max_floor", 10)
        self.declare_parameter("reach_confirm_frames", 20)
        self.declare_parameter("direction_window_len", 10)
        self.declare_parameter("stationary_sec", 3.0)
        self.declare_parameter("publish_min_interval_sec", 0.1)
        self.declare_parameter("show_image", True)
        self.declare_parameter("yolo_conf", 0.55)
        self.declare_parameter("yolo_imgsz", 640)
        self.declare_parameter("yolo_device", "0")
        self.declare_parameter("yolo_half", False)
        self.declare_parameter("yolo_weights", "/home/rpp/alicia_ws/xuanti-2.pt")
        self.declare_parameter("floor_yolo_weights", "")
        self.declare_parameter("enable_floor_arrow_priority", True)
        self.declare_parameter("priority_open_accum_frames", 2)
        self.declare_parameter("priority_open_accum_timeout_sec", 5.0)

    def _load_params(self) -> None:
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.output_image_topic = str(self.get_parameter("output_image_topic").value)
        self.target_floor_topic = str(self.get_parameter("target_floor_topic").value)
        self.floor_cmd_topic = str(self.get_parameter("floor_cmd_topic").value or "").strip()
        self.enable_floor_cmd_sub = bool(self.get_parameter("enable_floor_cmd_sub").value)
        self.info_topic = str(self.get_parameter("info_topic").value)
        self.current_floor_init = int(self.get_parameter("current_floor_init").value)
        self.target_floor_init = int(self.get_parameter("target_floor_init").value)
        self.min_floor = int(self.get_parameter("min_floor").value)
        self.max_floor = int(self.get_parameter("max_floor").value)
        self.reach_confirm_frames = max(1, int(self.get_parameter("reach_confirm_frames").value))
        self.direction_window_len = max(3, int(self.get_parameter("direction_window_len").value))
        self.stationary_sec = max(0.5, float(self.get_parameter("stationary_sec").value))
        self.publish_min_interval_sec = max(0.0, float(self.get_parameter("publish_min_interval_sec").value))
        self.show_image = bool(self.get_parameter("show_image").value)
        self.yolo_conf = float(self.get_parameter("yolo_conf").value)
        self.yolo_imgsz = int(self.get_parameter("yolo_imgsz").value)
        self.yolo_device = str(self.get_parameter("yolo_device").value).strip()
        self.yolo_half = bool(self.get_parameter("yolo_half").value)
        yolo_w = str(self.get_parameter("yolo_weights").value or "").strip()
        alias_w = str(self.get_parameter("floor_yolo_weights").value or "").strip()
        self.yolo_weights = yolo_w or alias_w
        self.enable_floor_arrow_priority = bool(self.get_parameter("enable_floor_arrow_priority").value)
        self.priority_open_accum_frames = max(
            1, int(self.get_parameter("priority_open_accum_frames").value)
        )
        self.priority_open_accum_timeout_sec = max(
            0.0, float(self.get_parameter("priority_open_accum_timeout_sec").value)
        )
        for side in ("left", "right"):
            self._side_state[side]["window"] = deque(maxlen=self.direction_window_len)
            self._side_state[side]["at_current_hits"] = deque(maxlen=self.reach_confirm_frames)

    def _coerce_init_floor(self, v: int) -> Optional[int]:
        """Map launch param to runtime floor; None if unset / out of range."""
        if self.min_floor <= int(v) <= self.max_floor:
            return int(v)
        return None

    def _reset_priority_accumulators(self) -> None:
        """Clear priority-path per-side hit counts and hit timestamps."""
        self._priority_side_accum = {"left": 0, "right": 0}
        self._priority_side_last_hit_ts = {"left": 0.0, "right": 0.0}

    def _reset_runtime_state(self) -> None:
        """Clear open-side / pending / per-side buffers after floor inputs change."""
        self._open_side = None
        self._pending_side = None
        self._pending_since = 0.0
        self._pending_floor = None
        self._reset_priority_accumulators()
        for side in ("left", "right"):
            self._side_state[side]["last_floor"] = None
            self._side_state[side]["stable_count"] = 0
            self._side_state[side]["window"].clear()
            self._side_state[side]["at_current_hits"].clear()
            self._side_state[side]["arrow_hits"].clear()
            self._side_state[side]["dir_last_floor"] = None
            self._side_state[side]["dir_last_change_ts"] = 0.0
            self._side_state[side]["run_state"] = "unknown"

    def _parse_floor_cmd_payload(self, raw: str) -> Tuple[Optional[int], Optional[int]]:
        """Parse current+target from /elevator/floor_cmd style messages."""
        raw = str(raw).strip()
        if not raw:
            return None, None
        cur: Optional[int] = None
        tgt: Optional[int] = None
        try:
            if raw.startswith("{") and raw.endswith("}"):
                obj = json.loads(raw)
                cur = obj.get("current_floor", obj.get("current"))
                tgt = obj.get("target_floor", obj.get("target"))
                if cur is not None:
                    cur = int(cur)
                if tgt is not None:
                    tgt = int(tgt)
            else:
                mcur = re.search(r"(?:current(?:_floor)?\s*[:=]\s*)(-?\d+)", raw, re.IGNORECASE)
                mtgt = re.search(r"(?:target(?:_floor)?\s*[:=]\s*)(-?\d+)", raw, re.IGNORECASE)
                if mcur and mtgt:
                    cur = int(mcur.group(1))
                    tgt = int(mtgt.group(1))
                else:
                    nums = re.findall(r"-?\d+", raw)
                    if len(nums) >= 2:
                        cur = int(nums[0])
                        tgt = int(nums[1])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None, None
        return cur, tgt

    def _on_floor_cmd(self, msg: String) -> None:
        """
        Runtime update for both current and target floor (no node restart).
        Compatible with bt_task_manager PublishFloorCmd JSON on /elevator/floor_cmd.
        """
        cur, tgt = self._parse_floor_cmd_payload(str(msg.data))
        if cur is None or tgt is None:
            self.get_logger().debug(f"floor_cmd ignored (need two integers): {msg.data!r}")
            return
        if not (self.min_floor <= cur <= self.max_floor and self.min_floor <= tgt <= self.max_floor):
            self.get_logger().warn(
                f"floor_cmd out of range: current={cur}, target={tgt}, "
                f"allowed=[{self.min_floor},{self.max_floor}]"
            )
            return
        self._current_floor_fixed = cur
        self._target_floor = tgt
        self._reset_runtime_state()
        self.get_logger().info(f"floor_cmd applied: current_floor={cur}, target_floor={tgt}")

    def _on_target_floor(self, msg: String) -> None:
        m = re.search(r"-?\d+", str(msg.data).strip())
        if not m:
            return
        val = int(m.group(0))
        if self.min_floor <= val <= self.max_floor:
            self._target_floor = val
            self._reset_runtime_state()

    def _required_direction(self) -> str:
        if self._target_floor is None or self._current_floor_fixed is None:
            return "unknown"
        if self._target_floor > self._current_floor_fixed:
            return "up"
        if self._target_floor < self._current_floor_fixed:
            return "down"
        return "static"

    def _update_run_state_realtime(self, side_name: str, floor_now: Optional[int], now_ts: float) -> str:
        st = self._side_state[side_name]
        prev = st["dir_last_floor"]
        last_change_ts = float(st["dir_last_change_ts"])
        run_state = str(st["run_state"])

        if floor_now is None:
            return run_state

        if prev is None:
            st["dir_last_floor"] = floor_now
            st["dir_last_change_ts"] = now_ts
            st["run_state"] = "unknown"
            return "unknown"

        if floor_now != prev:
            st["run_state"] = "up" if floor_now > prev else "down"
            st["dir_last_floor"] = floor_now
            st["dir_last_change_ts"] = now_ts
            return st["run_state"]

        if now_ts - last_change_ts >= self.stationary_sec:
            st["run_state"] = "static"
        return st["run_state"]

    @staticmethod
    def _norm(name: str) -> str:
        return str(name).strip().lower().replace(" ", "").replace("?", "")

    def _is_keep_cls(self, cls_name: str) -> bool:
        n = self._norm(cls_name)
        return n.isdigit() or n in {"up", "down", "上", "下", "uparrow", "downarrow"}

    def _floor_from_cls(self, cls_name: str) -> Optional[int]:
        n = self._norm(cls_name)
        m = re.search(r"\d{1,2}", n)
        if not m:
            return None
        v = int(m.group(0))
        return v if self.min_floor <= v <= self.max_floor else None

    @staticmethod
    def _arrow_dir_from_cls(cls_name: str) -> Optional[str]:
        """Resolve YOLO class name to 'up' / 'down' / None."""
        n = ElevatorFloorYoloPriorityOpen._norm(cls_name)
        if n in {"up", "上", "uparrow"}:
            return "up"
        if n in {"down", "下", "downarrow"}:
            return "down"
        return None

    def _compute_split_x(self, centers_x: list, fallback_mid: float) -> float:
        if not centers_x:
            return self._side_split_x if self._side_split_x is not None else fallback_mid
        xs = sorted(float(x) for x in centers_x)
        if len(xs) == 1:
            if self._side_split_x is not None:
                return self._side_split_x
            return fallback_mid
        max_gap = -1.0
        split = fallback_mid
        for i in range(len(xs) - 1):
            g = xs[i + 1] - xs[i]
            if g > max_gap:
                max_gap = g
                split = 0.5 * (xs[i] + xs[i + 1])
        return split

    @staticmethod
    def _arrow_blink_score(hist: deque) -> float:
        vals = list(hist)
        if len(vals) < 2:
            return 0.0
        transitions = 0
        for a, b in zip(vals[:-1], vals[1:]):
            if a != b:
                transitions += 1
        current_bonus = 0.2 if vals[-1] == 1 else 0.0
        return float(transitions) + current_bonus

    def _finalize_side_arrow_dir(self, side: Dict[str, Dict[str, Any]]) -> None:
        """Set side[s]['arrow_dir'] to 'up', 'down', or None from per-frame conf peaks."""
        for s in ("left", "right"):
            upc = float(side[s].get("arrow_up_conf", 0.0))
            dnc = float(side[s].get("arrow_down_conf", 0.0))
            if upc <= 0.0 and dnc <= 0.0:
                side[s]["arrow_dir"] = None
            elif upc >= dnc:
                side[s]["arrow_dir"] = "up" if upc > 0.0 else None
            else:
                side[s]["arrow_dir"] = "down"

    def _pick_priority_open_side(
        self, side: Dict[str, Dict[str, Any]], req_dir: str
    ) -> Optional[str]:
        """
        Highest priority: floor digit == current_floor AND arrow_dir == req_dir.
        If both sides qualify, prefer higher best_conf, then left.
        """
        if self._current_floor_fixed is None or req_dir not in ("up", "down"):
            return None
        matches: List[Tuple[str, float]] = []
        cur = self._current_floor_fixed
        for s in ("left", "right"):
            bf = side[s]["best_floor"]
            if bf is None or bf != cur:
                continue
            if side[s].get("arrow_dir") != req_dir:
                continue
            matches.append((s, float(side[s]["best_conf"])))
        if not matches:
            return None
        matches.sort(key=lambda x: (-x[1], 0 if x[0] == "left" else 1))
        return matches[0][0]

    def _on_image(self, msg: Image) -> None:
        now = time.time()
        if now - self._last_pub_time < self.publish_min_interval_sec:
            return
        self._last_pub_time = now

        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w = bgr.shape[:2]
        mid = w / 2.0

        side = {
            "left": {
                "detections": [],
                "best_floor": None,
                "best_conf": 0.0,
                "has_direction": False,
                "arrow_up_conf": 0.0,
                "arrow_down_conf": 0.0,
                "arrow_dir": None,
            },
            "right": {
                "detections": [],
                "best_floor": None,
                "best_conf": 0.0,
                "has_direction": False,
                "arrow_up_conf": 0.0,
                "arrow_down_conf": 0.0,
                "arrow_dir": None,
            },
        }

        res = self.model.predict(
            source=bgr,
            conf=self.yolo_conf,
            imgsz=self.yolo_imgsz,
            device=self.yolo_device,
            half=self.yolo_half,
            verbose=False,
        )
        det_buf = []
        if res and len(res) > 0 and getattr(res[0], "boxes", None) is not None:
            boxes = res[0].boxes
            names = res[0].names if hasattr(res[0], "names") else {}
            for i in range(len(boxes)):
                box = boxes[i]
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0]) if hasattr(box, "conf") else 0.0
                cls_id = int(box.cls[0]) if hasattr(box, "cls") else -1
                cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                if not self._is_keep_cls(cls_name):
                    continue
                cx = 0.5 * (x1 + x2)
                det_buf.append(
                    {
                        "cx": float(cx),
                        "cls": str(cls_name),
                        "conf": float(conf),
                        "box": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
                    }
                )

        split_x = self._compute_split_x([d["cx"] for d in det_buf], fallback_mid=mid)
        self._side_split_x = split_x

        for d in det_buf:
            s = "left" if d["cx"] < split_x else "right"
            side[s]["detections"].append(
                {
                    "cls": d["cls"],
                    "conf": round(float(d["conf"]), 4),
                    "box": d["box"],
                }
            )
            f = self._floor_from_cls(d["cls"])
            if f is not None and d["conf"] >= side[s]["best_conf"]:
                side[s]["best_floor"] = f
                side[s]["best_conf"] = float(d["conf"])
            if self._norm(d["cls"]) in {"up", "down", "上", "下", "uparrow", "downarrow"}:
                side[s]["has_direction"] = True
            ad = self._arrow_dir_from_cls(d["cls"])
            if ad == "up" and d["conf"] > side[s]["arrow_up_conf"]:
                side[s]["arrow_up_conf"] = float(d["conf"])
            if ad == "down" and d["conf"] > side[s]["arrow_down_conf"]:
                side[s]["arrow_down_conf"] = float(d["conf"])
            if self.show_image:
                color = (0, 255, 255) if s == "left" else (255, 255, 0)
                x1, y1, x2, y2 = d["box"]["x1"], d["box"]["y1"], d["box"]["x2"], d["box"]["y2"]
                cv2.rectangle(bgr, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    bgr,
                    f'{d["cls"]}:{d["conf"]:.2f}',
                    (int(x1), max(0, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )

        self._finalize_side_arrow_dir(side)

        for s in ("left", "right"):
            f = side[s]["best_floor"]
            st = self._side_state[s]
            st["window"].append(f)
            st["arrow_hits"].append(1 if side[s]["has_direction"] else 0)
            at_current = (
                self._current_floor_fixed is not None
                and f is not None
                and f == self._current_floor_fixed
            )
            st["at_current_hits"].append(1 if at_current else 0)
            hit_count = int(sum(st["at_current_hits"]))
            st["stable_count"] = hit_count
            side[s]["stable_count"] = hit_count
            side[s]["run_state"] = self._update_run_state_realtime(s, f, now)

        req_dir = self._required_direction()

        # --- Highest priority: per-side cumulative hits (non-consecutive) ---
        if (
            self.enable_floor_arrow_priority
            and self._open_side is None
            and self._current_floor_fixed is not None
        ):
            pick = self._pick_priority_open_side(side, req_dir)
            tmo = float(self.priority_open_accum_timeout_sec)
            if tmo > 0.0:
                for s in ("left", "right"):
                    if self._priority_side_accum[s] <= 0:
                        continue
                    if now - self._priority_side_last_hit_ts[s] > tmo:
                        self._priority_side_accum[s] = 0
                        self._priority_side_last_hit_ts[s] = 0.0
            if pick is not None:
                self._priority_side_accum[pick] += 1
                self._priority_side_last_hit_ts[pick] = now
                if self._priority_side_accum[pick] >= self.priority_open_accum_frames:
                    self._open_side = pick
                    self._pending_side = None
                    self._pending_since = 0.0
                    self._pending_floor = None
                    self._reset_priority_accumulators()
        elif not self.enable_floor_arrow_priority:
            self._reset_priority_accumulators()

        if self._open_side is None and self._current_floor_fixed is not None:
            candidates = []
            for s in ("left", "right"):
                n = int(self.reach_confirm_frames)
                miss_allow = (n // 5) if n >= 5 else (1 if n >= 3 else 0)
                k_required = max(1, n - miss_allow)
                at_current_stable = side[s]["stable_count"] >= k_required
                if not at_current_stable:
                    continue
                run_state = side[s]["run_state"]
                direction_ok = (
                    run_state == "static"
                    or req_dir == "unknown"
                    or req_dir == "static"
                    or run_state == req_dir
                )
                if not direction_ok:
                    continue
                if req_dir == "up" and run_state == "down":
                    continue
                if req_dir == "down" and run_state == "up":
                    continue
                candidates.append(s)
            left_floor = side["left"]["best_floor"]
            right_floor = side["right"]["best_floor"]

            if (
                self._pending_side is None
                and len(candidates) == 1
                and left_floor is not None
                and right_floor is not None
                and left_floor == right_floor
            ):
                self._pending_side = candidates[0]
                self._pending_since = now
                self._pending_floor = left_floor

            if self._pending_side is not None:
                if (
                    self._pending_floor is not None
                    and left_floor is not None
                    and right_floor is not None
                    and left_floor != right_floor
                ):
                    if left_floor == self._pending_floor and right_floor != self._pending_floor:
                        self._open_side = "left"
                    elif right_floor == self._pending_floor and left_floor != self._pending_floor:
                        self._open_side = "right"
                    elif "left" in candidates and "right" not in candidates:
                        self._open_side = "left"
                    elif "right" in candidates and "left" not in candidates:
                        self._open_side = "right"
                    else:
                        self._open_side = self._pending_side
                    self._pending_side = None
                    self._pending_since = 0.0
                    self._pending_floor = None
                elif now - self._pending_since >= self._candidate_window_sec:
                    if len(candidates) == 1:
                        self._open_side = candidates[0]
                    elif len(candidates) >= 2:
                        left_score = self._arrow_blink_score(self._side_state["left"]["arrow_hits"])
                        right_score = self._arrow_blink_score(self._side_state["right"]["arrow_hits"])
                        self._open_side = "right" if right_score > left_score else "left"
                    self._pending_side = None
                    self._pending_since = 0.0
                    self._pending_floor = None
            elif candidates:
                if len(candidates) == 1:
                    self._open_side = candidates[0]
                else:
                    left_score = self._arrow_blink_score(self._side_state["left"]["arrow_hits"])
                    right_score = self._arrow_blink_score(self._side_state["right"]["arrow_hits"])
                    if right_score > left_score:
                        self._open_side = "right"
                    else:
                        self._open_side = "left"

        if (
            self._open_side is not None
            and self._current_floor_fixed is not None
            and side[self._open_side]["best_floor"] != self._current_floor_fixed
        ):
            self._open_side = None
            self._pending_side = None
            self._pending_since = 0.0
            self._pending_floor = None
            self._reset_priority_accumulators()

        # Avoid carrying priority accum while another path holds open_side.
        if self._open_side is not None:
            self._reset_priority_accumulators()

        reached = self._open_side is not None
        current_floor = self._current_floor_fixed

        payload = {
            "target_floor": self._target_floor,
            "current_floor": current_floor,
            "reached": reached,
            "open_side": self._open_side,
        }

        m_info = String()
        m_info.data = json.dumps(payload, ensure_ascii=False)
        self.pub_info.publish(m_info)

        if self.show_image:
            cv2.line(bgr, (int(split_x), 0), (int(split_x), h - 1), (180, 180, 180), 1)
            ad_l = side["left"].get("arrow_dir")
            ad_r = side["right"].get("arrow_dir")
            pa = self._priority_side_accum
            tmo = float(self.priority_open_accum_timeout_sec)
            tmo_s = f" tmo={tmo:g}s" if tmo > 0.0 else " tmo=off"
            pr = (
                f" prio_acc L={pa['left']} R={pa['right']}/{self.priority_open_accum_frames}{tmo_s}"
                if self.enable_floor_arrow_priority and not reached
                else ""
            )
            txt = (
                f"target={self._target_floor} current={current_floor} "
                f"req={req_dir} arr L={ad_l} R={ad_r} "
                f"reached={reached} open={self._open_side}{pr}"
            )
            cv2.putText(bgr, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
            
            # Convert back to ROS Image and publish
            try:
                annotated_msg = self.bridge.cv2_to_imgmsg(bgr, encoding="bgr8")
                annotated_msg.header = msg.header # Preserve original timestamp and frame_id
                self.pub_image.publish(annotated_msg)
            except Exception as e:
                self.get_logger().error(f"Failed to publish annotated image: {e}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ElevatorFloorYoloPriorityOpen()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()