#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import SetBool
import time
import numpy as np

class MockPressButtonTask(Node):
    def __init__(self):
        super().__init__('mock_press_button_task')
        
        # 1. 声明并从 YAML 中加载参数 (如果没有 YAML，则使用默认值)
        # 对应 C++ 节点中 SetupStaticEnvironment 的坐标基准
        self.declare_parameter('target_x', -0.5)
        self.declare_parameter('target_y', 0.1)
        self.declare_parameter('target_z', 0.4)
        
        # 对应 C++ 节点构造函数中声明的话题和接口
        self.declare_parameter('button_pose_topic', '/detection/button_pose')
        self.declare_parameter('execute_topic', '/mission_control/start_execute')
        self.declare_parameter('approval_service', 'approve_execution')
        self.declare_parameter('world_frame', 'base_link')

        # 2. 读取当前参数值
        self.target_x = self.get_parameter('target_x').value
        self.target_y = self.get_parameter('target_y').value
        self.target_z = self.get_parameter('target_z').value
        self.pose_topic = self.get_parameter('button_pose_topic').value
        self.exec_topic = self.get_parameter('execute_topic').value
        self.svc_name = self.get_parameter('approval_service').value
        self.world_frame = self.get_parameter('world_frame').value

        # 3. 初始化通信接口
        self.pose_pub = self.create_publisher(PoseStamped, self.pose_topic, 10)
        self.exec_pub = self.create_publisher(String, self.exec_topic, 10)
        self.approval_client = self.create_client(SetBool, self.svc_name)
        
        self.get_logger().info(f"Initialized with YAML config. Target frame: {self.world_frame}")
        self.print_menu()

    def print_menu(self):
        print("\n" + "="*45)
        print(f"  MOCK CONTROL: X={self.target_x}, Y={self.target_y}, Z={self.target_z}")
        print("-" * 45)
        print("  [c] - CONFIGURE Target Pose (XYZ)")
        print("  [p] - PUBLISH Pose to Detection Topic")
        print("  [e] - SEND Execute Command")
        print("  [y] - APPROVE (Move Real Robot)")
        print("  [n] - REJECT  (Cancel Task)")
        print("  [q] - Quit")
        print("="*45)

    def config_pose(self):
        try:
            print("\n--- Update Target Coordinates ---")
            nx = input(f"New X [{self.target_x}]: ")
            ny = input(f"New Y [{self.target_y}]: ")
            nz = input(f"New Z [{self.target_z}]: ")
            if nx: self.target_x = float(nx)
            if ny: self.target_y = float(ny)
            if nz: self.target_z = float(nz)
            print(f"✅ Position updated to [{self.target_x}, {self.target_y}, {self.target_z}]")
        except ValueError:
            print("❌ Input error! Using previous values.")

    def send_pose(self):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.world_frame # 确保是 base_link
        
        # 1. 设定位置
        msg.pose.position.x = self.target_x
        msg.pose.position.y = self.target_y
        msg.pose.position.z = self.target_z
        
        # 2. 计算水平法向量 (Z轴)：指向 base_link 轴线，且 Z=0 确保墙面垂直
        # 向量从 (x, y, z) 指向 (0, 0, z)
        z_axis = np.array([-self.target_x, -self.target_y, 0.0])
        norm = np.linalg.norm(z_axis)
        if norm < 1e-6:
            z_axis = np.array([1.0, 0.0, 0.0]) 
        else:
            z_axis /= norm
        
        # 3. 设定 Up 向量 (Y轴)：因为墙面垂直，所以按钮的“上”就是世界的“上”
        y_axis = np.array([0.0, 0.0, 1.0])
        
        # 4. 计算 Side 向量 (X轴)：确保右手系
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        
        # 5. 构造旋转矩阵 [X, Y, Z]
        # 此时：Z(蓝)水平指向机器人，Y(绿)垂直向上，X(红)水平横向
        R = np.column_stack((x_axis, y_axis, z_axis))
        
        # 6. 稳健转换四元数
        q = np.empty((4,))
        t = np.trace(R)
        if t > 0.0:
            t = np.sqrt(t + 1.0)
            q[3] = 0.5 * t # w
            t = 0.5 / t
            q[0] = (R[2, 1] - R[1, 2]) * t # x
            q[1] = (R[0, 2] - R[2, 0]) * t # y
            q[2] = (R[1, 0] - R[0, 1]) * t # z
        else:
            i = np.argmax([R[0,0], R[1,1], R[2,2]])
            j, k = (i + 1) % 3, (i + 2) % 3
            t = np.sqrt(R[i,i] - R[j,j] - R[k,k] + 1.0)
            q[i] = 0.5 * t
            t = 0.5 / t
            q[3] = (R[k,j] - R[j,k]) * t
            q[j] = (R[i,j] + R[j,i]) * t
            q[k] = (R[i,k] + R[k,i]) * t

        q /= np.linalg.norm(q) # 强制归一化防止 MoveIt 报错

        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.pose_pub.publish(msg)
        self.get_logger().info(f"Published Vertical Wall Pose: Z-axis pointing to robot center.")

    def send_execute(self):
        msg = String()
        msg.data = "trigger_sequence"
        self.exec_pub.publish(msg)
        self.get_logger().info(f"Sent Trigger to {self.exec_topic}")

    def call_approval(self, status: bool):
        if not self.approval_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().error(f"Approval service '{self.svc_name}' not online!")
            return
            
        req = SetBool.Request()
        req.data = status
        future = self.approval_client.call_async(req)
        
        # 【核心修改】：这行代码会阻塞当前线程，但它内部会自动 spin，
        # 允许执行器去处理收到的服务响应。
        rclpy.spin_until_future_complete(self, future)
        
        if future.done():
            try:
                res = future.result()
                self.get_logger().info(f"MTC Node Response: {res.message}")
            except Exception as e:
                self.get_logger().error(f"Service call failed: {e}")

def main():
    rclpy.init()
    node = MockPressButtonTask()
    try:
        while rclpy.ok():
            cmd = input("\nEnter Command [c/p/e/y/n/q]: ").lower()
            if cmd == 'c': node.config_pose()
            elif cmd == 'p': node.send_pose()
            elif cmd == 'e': node.send_execute()
            elif cmd == 'y': node.call_approval(True)
            elif cmd == 'n': node.call_approval(False)
            elif cmd == 'q': break
            else: node.print_menu()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()