import os
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def launch_setup(context, *args, **kwargs):
    gripper_type = LaunchConfiguration('gripper_type').perform(context)
    
    alicia_moveit_share = get_package_share_directory('alicia_d_moveit')
    sys.path.append(os.path.join(alicia_moveit_share, 'launch'))
    
    try:
        from moveit_config_builder import get_versioned_moveit_config
    except ImportError:
        print("\033[1;31m[ERROR] 找不到 moveit_config_builder...\033[0m")
        return []

    # 1. 获取 MoveIt 核心参数
    moveit_config = get_versioned_moveit_config(
        gripper_type,
        use_fake_hardware=False,
    )
    
    # 2. 定位我们刚刚写的 YAML 配置文件
    mtc_config_file = os.path.join(
        get_package_share_directory('alicia_d_mtc'),
        'config',
        'elevator_press_mtc_node.yaml'
    )
    
    # 3. 启动节点，将 MoveIt 字典和 YAML 文件路径一同传入
    mtc_node = Node(
        package='alicia_d_mtc',
        executable='elevator_press_mtc_node',
        output='screen',
        parameters=[
            moveit_config.to_dict(), # 底层运动学/碰撞参数
            mtc_config_file          # 我们的业务逻辑参数
        ],
        prefix=['taskset -c 3'],
    )
    
    return [mtc_node]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'gripper_type',
            default_value='50mm',
            description='Gripper type: "50mm" or "100mm"'
        ),
        OpaqueFunction(function=launch_setup)
    ])