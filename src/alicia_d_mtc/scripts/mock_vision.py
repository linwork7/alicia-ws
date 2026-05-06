import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseArray, Pose
import json

class MockVisionNode(Node):
    def __init__(self):
        super().__init__('mock_vision_node')
        self.info_pub = self.create_publisher(String, '/vision/buttons_info', 10)
        self.pose_pub = self.create_publisher(PoseArray, '/vision/buttons', 10)
        self.timer = self.create_timer(1.0, self.timer_callback)
        self.get_logger().info("Mocking vision data for 'up' and 'down' buttons...")

    def timer_callback(self):
        # 1. 伪造供 BT 和 MTC 匹配标签用的 JSON
        mock_json = {
            "detections": [
                {"cls": "up", "base_pose": {"x": -0.5, "y": -0.2, "z": 0.3}},
                {"cls": "down", "base_pose": {"x": -0.5, "y": -0.2, "z": 0.2}}
            ]
        }
        msg_str = String()
        msg_str.data = json.dumps(mock_json)
        self.info_pub.publish(msg_str)

        # 2. 伪造供 MTC 规划用的 PoseArray
        msg_pose = PoseArray()
        msg_pose.header.frame_id = "base_link"
        msg_pose.header.stamp = self.get_clock().now().to_msg()
        
        pose_up = Pose()
        pose_up.position.x = -0.5
        pose_up.position.y = -0.2
        pose_up.position.z = 0.3
        # 默认按钮法线方向
        pose_up.orientation.w = 1.0 
        
        pose_down = Pose()
        pose_down.position.x = -0.5
        pose_down.position.y = -0.2
        pose_down.position.z = 0.2
        pose_down.orientation.w = 1.0
        
        msg_pose.poses = [pose_up, pose_down]
        self.pose_pub.publish(msg_pose)

def main():
    rclpy.init()
    node = MockVisionNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()