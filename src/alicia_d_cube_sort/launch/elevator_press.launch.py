#!/usr/bin/env python3
import os
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Common args
    use_yolo = DeclareLaunchArgument('use_yolo', default_value='true')
    yolo_weights = DeclareLaunchArgument('yolo_weights', default_value='')
    depth_mode = DeclareLaunchArgument('depth_mode', default_value='true')
    show_image = DeclareLaunchArgument('show_image', default_value='true')
    base_frame = DeclareLaunchArgument('base_frame', default_value='base_link')
    camera_frame = DeclareLaunchArgument('camera_frame', default_value='camera_color_optical_frame')
    color_topic = DeclareLaunchArgument('color_topic', default_value='/camera/camera/color/image_raw')
    color_info_topic = DeclareLaunchArgument('color_info_topic', default_value='/camera/camera/color/camera_info')
    depth_topic = DeclareLaunchArgument('depth_topic', default_value='/camera/camera/aligned_depth_to_color/image_raw')
    depth_info_topic = DeclareLaunchArgument('depth_info_topic', default_value='/camera/camera/depth/camera_info')
    # Which button label to press (matches 'cls' in /vision/buttons_info)
    press_button = DeclareLaunchArgument('press_button', default_value='')
    # Command topic name (String label) to trigger a one-shot press cycle
    command_topic = DeclareLaunchArgument('command_topic', default_value='/elevator/press_cmd')
    # Timeout for a request to find target after command (seconds)
    request_timeout_sec = DeclareLaunchArgument('request_timeout_sec', default_value='5.0')

    # Hand-eye TF publisher args (inline static TF publisher; no extra package required)
    hand_eye_yaml = DeclareLaunchArgument(
        'hand_eye_yaml',
        default_value='/home/fz/alicia_ws/src/alicia_d_calibration/config/hand_eye_calibration_result.yaml'
    )

    # Detection node (reuse cube_detection.py with YOLO)
    detector = Node(
        package='alicia_d_cube_sort',
        executable='cube_detection.py',
        name='cube_detector',
        output='screen',
        parameters=[{
            'depth_mode': LaunchConfiguration('depth_mode'),
            'show_image': LaunchConfiguration('show_image'),
            'camera_frame': LaunchConfiguration('camera_frame'),
            'base_frame': LaunchConfiguration('base_frame'),
            'color_topic': LaunchConfiguration('color_topic'),
            'color_info_topic': LaunchConfiguration('color_info_topic'),
            'depth_topic': LaunchConfiguration('depth_topic'),
            'depth_info_topic': LaunchConfiguration('depth_info_topic'),
            'use_yolo': LaunchConfiguration('use_yolo'),
            'yolo_weights': LaunchConfiguration('yolo_weights')
        }]
    )

    # Inline loader to create a static_transform_publisher from YAML
    def create_hand_eye_tf_node(context, *args, **kwargs):
        yaml_arg = LaunchConfiguration('hand_eye_yaml').perform(context)
        yaml_path = yaml_arg
        # Resolve relative path similar to cube_detection.launch.py
        if not os.path.isabs(yaml_path):
            try:
                pkg_share = get_package_share_directory('alicia_d_calibration')
                workspace_root = os.path.abspath(os.path.join(pkg_share, '..', '..', '..', '..'))
                candidate = os.path.join(workspace_root, 'src', 'alicia_d_calibration', 'config', yaml_arg)
                if os.path.exists(candidate):
                    yaml_path = candidate
            except Exception:
                pass
        nodes = []
        try:
            if os.path.exists(yaml_path):
                with open(yaml_path, 'r') as f:
                    data = yaml.safe_load(f) or {}
                # Try common schema: hand_eye_calibration -> transform -> translation/rotation(quaternion)
                he = data.get('hand_eye_calibration', {})
                transform = he.get('transform', {})
                trans = transform.get('translation', {})
                rot = transform.get('rotation', {}).get('quaternion', {})
                parent = he.get('frame_id', 'gripper_center')
                child = he.get('child_frame_id', 'camera_link')
                # Fallbacks if direct fields are present
                tx = float(trans.get('x', trans.get('tx', 0.0)))
                ty = float(trans.get('y', trans.get('ty', 0.0)))
                tz = float(trans.get('z', trans.get('tz', 0.0)))
                qx = float(rot.get('x', rot.get('qx', 0.0)))
                qy = float(rot.get('y', rot.get('qy', 0.0)))
                qz = float(rot.get('z', rot.get('qz', 0.0)))
                qw = float(rot.get('w', rot.get('qw', 1.0)))
                static_tf = Node(
                    package='tf2_ros',
                    executable='static_transform_publisher',
                    name='hand_eye_tf_publisher',
                    arguments=[
                        str(tx), str(ty), str(tz),
                        str(qx), str(qy), str(qz), str(qw),
                        parent, child
                    ],
                    output='screen'
                )
                nodes.append(static_tf)
            else:
                # File missing; launch without TF (detector may warn)
                pass
        except Exception:
            # Swallow errors to not block bring-up; detector will warn if TF missing
            pass
        return nodes

    # Planner node
    planner = Node(
        package='alicia_d_cube_sort',
        executable='elevator_press.py',
        name='elevator_press_planner',
        output='screen',
        parameters=[{
            'buttons_topic': '/vision/buttons',
            'base_frame': LaunchConfiguration('base_frame'),
            'approach_dist_m': 0.04,
            'press_depth_m': 0.012,
            'retreat_dist_m': 0.04,
            'contact_offset_dx': 0.0,
            'contact_offset_dy': 0.0,
            'contact_offset_dz': 0.0,
            'ee_rpy_deg': [0.0, 0.0, 0.0],
            'ee_press_axis': 'x',
            # Execution params
            'dry_run': False,
            'planning_group': 'manipulator',
            'ee_link': 'tool0',
            'vel_scaling': 0.2,
            'acc_scaling': 0.2,
            'use_cartesian': True,
            'cartesian_eef_step': 0.01,
            'cartesian_jump_threshold': 0.0,
            # Save the first detected target for debugging/tracing
            'save_last_button': True,
            'save_path': os.path.expanduser('~/.ros/last_button.yaml')
            ,
            # Subscribe to rich info and select by label if provided
            'buttons_info_topic': '/vision/buttons_info',
            'press_button': LaunchConfiguration('press_button'),
            'command_topic': LaunchConfiguration('command_topic'),
            'request_timeout_sec': LaunchConfiguration('request_timeout_sec')
        }]
    )

    # Delay planner start slightly to ensure detector, TF, and CameraInfo are ready
    delayed_planner = TimerAction(
        period=5.0,
        actions=[planner]
    )

    return LaunchDescription([
        use_yolo, yolo_weights, depth_mode, show_image, base_frame, camera_frame,
        color_topic, color_info_topic, depth_topic, depth_info_topic,
        press_button, command_topic, request_timeout_sec,
        hand_eye_yaml,
        OpaqueFunction(function=create_hand_eye_tf_node),
        detector,
        delayed_planner
    ])


