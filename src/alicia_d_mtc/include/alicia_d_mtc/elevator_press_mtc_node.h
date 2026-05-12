#pragma once

#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/planning_scene_monitor/planning_scene_monitor.h>
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/task.h>

#include <Eigen/Geometry>
#include <atomic>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <visualization_msgs/msg/marker.hpp>

namespace mtc = moveit::task_constructor;

class ElevatorPressTaskNode : public rclcpp::Node {
 public:
  ElevatorPressTaskNode(const rclcpp::NodeOptions& options);

  void ButtonPoseCallback(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
  void ExecuteCallback(const std_msgs::msg::String::SharedPtr msg);
  void JointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg);
  void ApprovalServiceCallback(
      const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
      std::shared_ptr<std_srvs::srv::SetBool::Response> response);

  void InitPlanners();
  void InitStaticEnvironment();
  void SetupTask(const std::string& custom_return_pose = "");
  void DoTask();
  void VisualizeButton();

  void PoseArrayCallback(const geometry_msgs::msg::PoseArray::SharedPtr msg);
  void VisionInfoCallback(const std_msgs::msg::String::SharedPtr msg);
  void CommandCallback(const std_msgs::msg::String::SharedPtr msg);
  std::string ParseCommand(const std::string& raw_cmd);
  void PublishStatus(const std::string& status);

  void ExecuteJointTargetTask(
      const std::map<std::string, double>& target_joints,
      const std::string& task_name);

  void ExecuteNamedPoseTask(const std::string& target_pose_name);

  void GripperNamedTask(const std::string& target_name);

  enum class ApprovalState : int { WAITING, APPROVED, REJECTED };

 public:
  //   mtc::Task task_;
  std::unique_ptr<mtc::Task> task_ptr_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr debug_pose_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr
      button_marker_pub_;

  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr
      button_pose_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr execute_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr
      joint_state_sub_;

  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr approval_service_;

  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr targets_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr vision_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr cmd_sub_;

 private:
  moveit::core::RobotModelConstPtr robot_model_;
  std::shared_ptr<mtc::solvers::PipelinePlanner> pipeline_planner_;
  std::shared_ptr<mtc::solvers::CartesianPath> cartesian_planner_;

  Eigen::Affine3d latest_button_pose_;
  std::atomic<bool> has_valid_pose_;
  std::atomic<bool> has_valid_task_;
  std::atomic<bool> is_busy_;
  std::atomic<ApprovalState> approval_state_;

  std::map<std::string, double> current_joints_;
  std::mutex joint_mutex_;

  geometry_msgs::msg::PoseArray latest_pose_array_;
  nlohmann::json latest_buttons_info_;
  std::mutex vision_mutex_;
  std::shared_ptr<moveit::planning_interface::MoveGroupInterface>
      move_group_ptr_;

  std::shared_ptr<moveit::planning_interface::MoveGroupInterface>
      gripper_group_ptr_;

  std::shared_ptr<moveit::planning_interface::PlanningSceneInterface> psi_ptr_;
  planning_scene_monitor::PlanningSceneMonitorPtr psm_ptr_;

  double press_dist_ = 0.0;

  std::mutex status_mutex_;
  std::string current_status_ = "ready";
  rclcpp::Time status_hold_until_;
};