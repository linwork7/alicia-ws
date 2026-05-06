#include <moveit/move_group_interface/move_group_interface.h>

#include <rclcpp/rclcpp.hpp>
#include <thread>

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);

  // Allow MoveIt to read all necessary parameters
  rclcpp::NodeOptions node_options;
  node_options.automatically_declare_parameters_from_overrides(true);
  auto node = rclcpp::Node::make_shared("alicia_move_node", node_options);

  // Check command line arguments
  if (argc < 2) {
    RCLCPP_ERROR(node->get_logger(), "Error: Missing target pose name!");
    RCLCPP_INFO(node->get_logger(),
                "Usage: ros2 run alicia_d_moveit move_alicia grab_ready");
    return 1;
  }
  std::string target_pose = argv[1];

  // Start the node in a background thread to prevent MoveIt action server
  // deadlocks
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner = std::thread([&executor]() { executor.spin(); });

  // Instantiate the MoveGroupInterface
  using moveit::planning_interface::MoveGroupInterface;
  MoveGroupInterface move_group(node, "Alicia");
  move_group.setMaxVelocityScalingFactor(0.8);
  move_group.setMaxAccelerationScalingFactor(0.8);
  // Set the target pose based on the name defined in the SRDF
  RCLCPP_INFO(node->get_logger(), "Planning to move to pose: '%s'...",
              target_pose.c_str());
  move_group.setNamedTarget(target_pose);

  // Perform motion planning
  MoveGroupInterface::Plan my_plan;
  bool success =
      (move_group.plan(my_plan) == moveit::core::MoveItErrorCode::SUCCESS);

  // Execute the trajectory if planning was successful
  if (success) {
    RCLCPP_INFO(node->get_logger(), "Planning successful! Starting to move...");
    move_group.execute(my_plan);
    RCLCPP_INFO(node->get_logger(), "Movement complete!");
  } else {
    RCLCPP_ERROR(node->get_logger(),
                 "Planning failed! Please check if the SRDF state name is "
                 "correct or if there are collisions.");
  }

  // Clean up and shutdown
  rclcpp::shutdown();
  spinner.join();
  return 0;
}