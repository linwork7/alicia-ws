#include "alicia_d_mtc/elevator_press_mtc_node.h"

#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/stages/current_state.h>
#include <moveit/task_constructor/stages/fixed_state.h>
#include <moveit/task_constructor/stages/move_relative.h>
#include <moveit/task_constructor/stages/move_to.h>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose_array.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_task_constructor_msgs/action/execute_task_solution.hpp>
#include <nlohmann/json.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <thread>
using json = nlohmann::json;

ElevatorPressTaskNode::ElevatorPressTaskNode(const rclcpp::NodeOptions& options)
    : Node("elevator_press_mtc_node", options),
      latest_button_pose_(Eigen::Affine3d::Identity()),
      has_valid_pose_(false),
      has_valid_task_(false),
      is_busy_(false),
      approval_state_(ApprovalState::WAITING) {
  rclcpp::QoS qos(1);
  qos.transient_local();
  debug_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
      "debug_goal_pose", qos);
  button_marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
      "button_visual_marker", 10);

  std::string pose_topic, execute_topic;
  this->get_parameter("button_pose_topic", pose_topic);
  this->get_parameter("execute_topic", execute_topic);

  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Listening for button poses on: " << pose_topic);
  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Listening for execute trigger on: " << execute_topic);

  button_pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
      pose_topic, 10,
      std::bind(&ElevatorPressTaskNode::ButtonPoseCallback, this,
                std::placeholders::_1));

  execute_sub_ = this->create_subscription<std_msgs::msg::String>(
      execute_topic, 10,
      std::bind(&ElevatorPressTaskNode::ExecuteCallback, this,
                std::placeholders::_1));

  // this->declare_parameter<std::string>("joint_state_topic", "/joint_states");
  std::string joint_topic =
      this->get_parameter("joint_state_topic").as_string();

  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Listening for joint states on: " << joint_topic);

  joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      joint_topic, 10,
      std::bind(&ElevatorPressTaskNode::JointStateCallback, this,
                std::placeholders::_1));

  // this->declare_parameter<bool>("require_human_approval", true);
  // this->declare_parameter<std::string>("approval_service",
  // "approve_execution");
  std::string approval_service_topic =
      this->get_parameter("approval_service").as_string();

  approval_service_ = this->create_service<std_srvs::srv::SetBool>(
      approval_service_topic,
      std::bind(&ElevatorPressTaskNode::ApprovalServiceCallback, this,
                std::placeholders::_1, std::placeholders::_2));

  status_pub_ =
      this->create_publisher<std_msgs::msg::String>("/move_to_base_status", 10);

  std::string target_topic =
      this->declare_parameter<std::string>("target_topic", "/vision/buttons");
  std::string vision_topic = this->declare_parameter<std::string>(
      "buttons_info_topic", "/vision/buttons_info");
  std::string cmd_topic = this->declare_parameter<std::string>(
      "command_topic", "/move_to_base_cmd");

  // targets_sub_ = this->create_subscription<geometry_msgs::msg::PoseArray>(
  //     target_topic, 10,
  //     std::bind(&ElevatorPressTaskNode::PoseArrayCallback, this,
  //               std::placeholders::_1));
  vision_sub_ = this->create_subscription<std_msgs::msg::String>(
      vision_topic, 10,
      std::bind(&ElevatorPressTaskNode::VisionInfoCallback, this,
                std::placeholders::_1));
  cmd_sub_ = this->create_subscription<std_msgs::msg::String>(
      cmd_topic, 10,
      std::bind(&ElevatorPressTaskNode::CommandCallback, this,
                std::placeholders::_1));

  status_hold_until_ = this->now();

  status_timer_ = this->create_wall_timer(std::chrono::seconds(1), [this]() {
    std::lock_guard<std::mutex> lock(status_mutex_);

    if (this->now() < status_hold_until_) {
    } else {
      if (!is_busy_.load() && current_status_ != "ready") {
        current_status_ = "ready";
      }
    }

    std_msgs::msg::String msg;
    msg.data = current_status_;
    status_pub_->publish(msg);
  });

  press_dist_ = this->get_parameter("press_distance").as_double();
}

void ElevatorPressTaskNode::ButtonPoseCallback(
    const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
  if (is_busy_.load()) {
    RCLCPP_WARN(this->get_logger(),
                "Robot is executing a task. Dropping new pose.");
    return;
  }

  Eigen::Vector3d translation(msg->pose.position.x, msg->pose.position.y,
                              msg->pose.position.z);
  Eigen::Quaterniond rotation(msg->pose.orientation.w, msg->pose.orientation.x,
                              msg->pose.orientation.y, msg->pose.orientation.z);

  latest_button_pose_ = Eigen::Translation3d(translation) * rotation;
  has_valid_pose_.store(true);

  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Received new button pose! Translation: ["
                         << latest_button_pose_.translation().transpose()
                         << "]. Building task...");

  bool enable_button_vis = true;
  this->get_parameter("enable_button_visualization", enable_button_vis);
  if (enable_button_vis) {
    VisualizeButton();
  }

  SetupTask();
  has_valid_task_.store(true);

  RCLCPP_INFO(this->get_logger(),
              "Task built successfully. Waiting for execution trigger...");
}

void ElevatorPressTaskNode::ExecuteCallback(
    const std_msgs::msg::String::SharedPtr msg) {
  if (!has_valid_task_.load()) {
    RCLCPP_WARN(this->get_logger(),
                "No valid task prepared! Please send a button pose first.");
    return;
  }

  if (is_busy_.load()) {
    RCLCPP_WARN(this->get_logger(),
                "Robot is already busy executing. Ignoring trigger.");
    return;
  }

  RCLCPP_INFO_STREAM(this->get_logger(), "Received execute trigger: ["
                                             << msg->data
                                             << "]. Starting task...");
  is_busy_.store(true);

  std::thread([this]() {
    DoTask();
    is_busy_.store(false);
    has_valid_task_.store(false);
    RCLCPP_INFO(this->get_logger(), "Ready for new button poses.");
  }).detach();
}

void ElevatorPressTaskNode::ApprovalServiceCallback(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
  if (request->data) {
    approval_state_.store(ApprovalState::APPROVED);
    response->success = true;
    response->message = "Execution APPROVED. Robot is moving!";
    RCLCPP_INFO(this->get_logger(), "Received APPROVAL from operator.");
  } else {
    approval_state_.store(ApprovalState::REJECTED);
    response->success = true;
    response->message = "Execution REJECTED. Task aborted.";
    RCLCPP_WARN(this->get_logger(), "Received REJECTION from operator.");
  }
}

void ElevatorPressTaskNode::JointStateCallback(
    const sensor_msgs::msg::JointState::SharedPtr msg) {
  std::lock_guard<std::mutex> lock(joint_mutex_);
  for (size_t i = 0; i < msg->name.size(); ++i) {
    current_joints_[msg->name[i]] = msg->position[i];
  }
}

void ElevatorPressTaskNode::InitPlanners() {
  RCLCPP_INFO(this->get_logger(),
              "Loading Robot Model via RobotModelLoader...");

  robot_model_loader::RobotModelLoader robot_model_loader(
      this->shared_from_this(), "robot_description");

  robot_model_ = robot_model_loader.getModel();

  if (robot_model_ == nullptr) {
    RCLCPP_ERROR(this->get_logger(),
                 "Unable to construct robot model! Please check if move_group "
                 "is providing 'robot_description'.");
    return;
  }

  RCLCPP_INFO(this->get_logger(),
              "Initializing MTC Solvers (This only happens once)...");

  pipeline_planner_ =
      std::make_shared<mtc::solvers::PipelinePlanner>(this->shared_from_this());

  pipeline_planner_->setProperty("robot_model", robot_model_);

  double ompl_scale_factor =
      this->get_parameter("ompl_scale_factor").as_double();
  double ompl_acc_factor = this->get_parameter("ompl_acc_factor").as_double();

  pipeline_planner_->setProperty("max_velocity_scaling_factor",
                                 ompl_scale_factor);
  pipeline_planner_->setProperty("max_acceleration_scaling_factor",
                                 ompl_acc_factor);
  double max_velocity =
      this->get_parameter("cartesian_max_velocity").as_double();
  double step_size = this->get_parameter("cartesian_step_size").as_double();

  cartesian_planner_ = std::make_shared<mtc::solvers::CartesianPath>();
  cartesian_planner_->setProperty("robot_model", robot_model_);
  cartesian_planner_->setMaxVelocityScalingFactor(max_velocity);
  cartesian_planner_->setStepSize(step_size);

  RCLCPP_INFO(this->get_logger(), "MTC Solvers initialized successfully.");

  RCLCPP_INFO(this->get_logger(), "Initializing MoveGroupInterface...");

  move_group_ptr_ =
      std::make_shared<moveit::planning_interface::MoveGroupInterface>(
          this->shared_from_this(),
          this->get_parameter("arm_group").as_string());

  move_group_ptr_->setMaxVelocityScalingFactor(0.8);
  move_group_ptr_->setMaxAccelerationScalingFactor(0.8);

  RCLCPP_INFO(this->get_logger(),
              "MoveGroupInterface and MTC Solvers initialized successfully.");

  std::string gripper_group_name =
      this->declare_parameter<std::string>("gripper_group", "Gripper");
  gripper_group_ptr_ =
      std::make_shared<moveit::planning_interface::MoveGroupInterface>(
          this->shared_from_this(), gripper_group_name);
  gripper_group_ptr_->setMaxVelocityScalingFactor(1.0);
  gripper_group_ptr_->setMaxAccelerationScalingFactor(1.0);

  RCLCPP_INFO(this->get_logger(),
              "Starting persistent PlanningSceneMonitor...");
  psm_ptr_ = std::make_shared<planning_scene_monitor::PlanningSceneMonitor>(
      this->shared_from_this(), "robot_description");

  if (psm_ptr_->getPlanningScene()) {
    std::string joint_topic =
        this->get_parameter("joint_state_topic").as_string();
    psm_ptr_->startStateMonitor(joint_topic);
    psm_ptr_->startSceneMonitor();
    psm_ptr_->startWorldGeometryMonitor();
    RCLCPP_INFO(this->get_logger(),
                "PSM started successfully. Scene cached in memory.");
  } else {
    RCLCPP_ERROR(this->get_logger(), "Failed to start PSM!");
  }
}

void ElevatorPressTaskNode::InitStaticEnvironment() {
  psi_ptr_ =
      std::make_shared<moveit::planning_interface::PlanningSceneInterface>();
  std::vector<moveit_msgs::msg::CollisionObject> objects;
  const std::string world_frame =
      this->get_parameter("world_frame").as_string();

  // === 1. box ===
  std::vector<double> box_dims =
      this->get_parameter("front_box_dimensions").as_double_array();
  std::vector<double> box_pos =
      this->get_parameter("front_box_position").as_double_array();

  moveit_msgs::msg::CollisionObject front_box;
  front_box.header.frame_id = world_frame;
  front_box.id = "static_front_box";

  shape_msgs::msg::SolidPrimitive box_primitive;
  box_primitive.type = shape_msgs::msg::SolidPrimitive::BOX;
  box_primitive.dimensions = {box_dims[0], box_dims[1], box_dims[2]};

  geometry_msgs::msg::Pose box_pose;
  box_pose.position.x = box_pos[0];
  box_pose.position.y = box_pos[1];
  box_pose.position.z = box_pos[2];
  box_pose.orientation.w = 1.0;

  front_box.primitives.push_back(box_primitive);
  front_box.primitive_poses.push_back(box_pose);
  front_box.operation = front_box.ADD;
  objects.push_back(front_box);

  // === 2. base link stand ===
  std::vector<double> stand_dims =
      this->get_parameter("base_stand_dimensions").as_double_array();
  std::vector<double> stand_pos =
      this->get_parameter("base_stand_position").as_double_array();

  moveit_msgs::msg::CollisionObject base_stand;
  base_stand.header.frame_id = world_frame;
  base_stand.id = "static_base_stand";

  shape_msgs::msg::SolidPrimitive stand_primitive;
  stand_primitive.type = shape_msgs::msg::SolidPrimitive::BOX;
  stand_primitive.dimensions = {stand_dims[0], stand_dims[1], stand_dims[2]};

  geometry_msgs::msg::Pose stand_pose;
  stand_pose.position.x = stand_pos[0];
  stand_pose.position.y = stand_pos[1];
  stand_pose.position.z = stand_pos[2];
  stand_pose.orientation.w = 1.0;

  base_stand.primitives.push_back(stand_primitive);
  base_stand.primitive_poses.push_back(stand_pose);
  base_stand.operation = base_stand.ADD;
  objects.push_back(base_stand);

  psi_ptr_->applyCollisionObjects(objects);
  RCLCPP_INFO(
      this->get_logger(),
      "Static environment (front box & base stand) added to Planning Scene.");
}

void ElevatorPressTaskNode::VisualizeButton() {
  if (!has_valid_pose_.load()) return;

  visualization_msgs::msg::Marker marker;
  marker.header.frame_id = "base_link";
  marker.header.stamp = this->now();
  marker.ns = "button";
  marker.id = 0;

  marker.type = visualization_msgs::msg::Marker::CUBE;
  marker.action = visualization_msgs::msg::Marker::ADD;

  marker.pose.position.x = latest_button_pose_.translation().x();
  marker.pose.position.y = latest_button_pose_.translation().y();
  marker.pose.position.z = latest_button_pose_.translation().z();
  Eigen::Quaterniond q_btn(latest_button_pose_.linear());
  marker.pose.orientation.w = q_btn.w();
  marker.pose.orientation.x = q_btn.x();
  marker.pose.orientation.y = q_btn.y();
  marker.pose.orientation.z = q_btn.z();

  marker.scale.x = 0.05;  // 厚度
  marker.scale.y = 0.05;  // 宽
  marker.scale.z = 0.02;  // 高

  marker.color.r = 1.0f;
  marker.color.g = 0.0f;
  marker.color.b = 0.0f;
  marker.color.a = 0.6f;

  button_marker_pub_->publish(marker);
  RCLCPP_INFO(this->get_logger(),
              "Visual marker published! (No collision effect)");
}

void ElevatorPressTaskNode::SetupTask(const std::string& custom_return_pose) {
  if (!has_valid_pose_.load()) return;

  if (task_ptr_) {
    std::thread([](std::unique_ptr<mtc::Task> /*old_task*/) {},
                std::move(task_ptr_))
        .detach();
  }

  task_ptr_ = std::make_unique<mtc::Task>("press_button_task");
  task_ptr_->setRobotModel(robot_model_);

  std::map<std::string, double> filtered_joints;
  const auto& joint_names = task_ptr_->getRobotModel()
                                ->getJointModelGroup("Alicia")
                                ->getActiveJointModelNames();

  std::lock_guard<std::mutex> lock(joint_mutex_);
  for (const auto& name : joint_names) {
    if (current_joints_.count(name)) {
      filtered_joints[name] = current_joints_[name];
    }
  }

  if (filtered_joints.empty()) {
    RCLCPP_WARN(this->get_logger(),
                "No joint states received yet, cannot record initial posture!");
  }

  const std::string arm_group = this->get_parameter("arm_group").as_string();
  const std::string ee_link = this->get_parameter("ee_link").as_string();
  const std::string world_frame =
      this->get_parameter("world_frame").as_string();

  double offset_dist = this->get_parameter("approach_offset_dist").as_double();
  double retreat_dist = this->get_parameter("retreat_distance").as_double();

  auto current_state_stage =
      std::make_unique<mtc::stages::FixedState>("Current State");

  if (psm_ptr_) {
    planning_scene_monitor::LockedPlanningSceneRO ls(psm_ptr_);

    planning_scene::PlanningScenePtr scene_copy =
        planning_scene::PlanningScene::clone(ls);

    current_state_stage->setState(scene_copy);
  } else {
    RCLCPP_ERROR(this->get_logger(),
                 "PSM is not initialized! This should never happen.");
  }

  task_ptr_->add(std::move(current_state_stage));

  // --- Approach ---
  auto approach = std::make_unique<mtc::stages::MoveTo>("Approach Button",
                                                        pipeline_planner_);
  approach->setGroup(arm_group);
  approach->setIKFrame(ee_link);

  geometry_msgs::msg::PoseStamped target_pose;
  target_pose.header.frame_id = world_frame;

  Eigen::Vector3d button_pos = latest_button_pose_.translation();

  std::vector<double> comp_xyz;
  try {
    comp_xyz = this->get_parameter("button_compensation_xyz").as_double_array();
  } catch (const rclcpp::exceptions::ParameterNotDeclaredException& e) {
    comp_xyz = {0.0, 0.0, 0.015};
    RCLCPP_WARN(this->get_logger(),
                "Parameter 'button_compensation_xyz' not found, using default: "
                "[0, 0, 0.015]");
  }

  if (comp_xyz.size() >= 3) {
    button_pos.x() += comp_xyz[0];
    button_pos.y() += comp_xyz[1];
    button_pos.z() += comp_xyz[2];
    RCLCPP_INFO(this->get_logger(),
                "Applied XYZ compensation: [%.3f, %.3f, %.3f]", comp_xyz[0],
                comp_xyz[1], comp_xyz[2]);
  } else {
    RCLCPP_WARN(
        this->get_logger(),
        "Invalid 'button_compensation_xyz' size, skipping compensation.");
  }

  // 1. 确定 EE 的 Z 轴：必须与按钮法线相反，指向墙面
  Eigen::Vector3d panel_normal =
      latest_button_pose_.linear() * Eigen::Vector3d::UnitZ();
  Eigen::Vector3d z_axis = -panel_normal.normalized();

  // 2. 确定辅助向量：世界坐标系的“下”方向
  Eigen::Vector3d world_down(0.0, 0.0, -1.0);

  // 3. 计算 EE 的 Y 轴 (垂直于 Z 轴和下方向)
  Eigen::Vector3d y_axis = z_axis.cross(world_down).normalized();

  Eigen::Vector3d x_axis = y_axis.cross(z_axis).normalized();

  Eigen::Matrix3d rotation_matrix;
  rotation_matrix.col(0) = x_axis;
  rotation_matrix.col(1) = y_axis;
  rotation_matrix.col(2) = z_axis;  // 蓝色轴 (Local Z) -> 刺向墙面

  Eigen::Quaterniond dynamic_q(rotation_matrix);
  dynamic_q.normalize();

  target_pose.pose.orientation.x = dynamic_q.x();
  target_pose.pose.orientation.y = dynamic_q.y();
  target_pose.pose.orientation.z = dynamic_q.z();
  target_pose.pose.orientation.w = dynamic_q.w();

  target_pose.pose.position.x =
      button_pos.x() + (panel_normal.x() * offset_dist);
  target_pose.pose.position.y =
      button_pos.y() + (panel_normal.y() * offset_dist);
  target_pose.pose.position.z =
      button_pos.z() + (panel_normal.z() * offset_dist);

  target_pose.header.stamp = this->now();
  debug_pose_pub_->publish(target_pose);

  approach->setGoal(target_pose);
  task_ptr_->add(std::move(approach));

  // --- Press ---
  auto press =
      std::make_unique<mtc::stages::MoveRelative>("Press", cartesian_planner_);
  press->setGroup(arm_group);
  press->setIKFrame(ee_link);
  geometry_msgs::msg::Vector3Stamped press_vec;
  press_vec.header.frame_id = ee_link;
  press_vec.vector.x = 0.0;
  press_vec.vector.y = 0.0;
  press_vec.vector.z = press_dist_;
  press->setDirection(press_vec);
  task_ptr_->add(std::move(press));

  // --- Retreat ---
  auto retreat = std::make_unique<mtc::stages::MoveRelative>(
      "Retreat", cartesian_planner_);
  retreat->setGroup(arm_group);
  retreat->setIKFrame(ee_link);
  geometry_msgs::msg::Vector3Stamped retreat_vec;
  retreat_vec.header.frame_id = ee_link;
  retreat_vec.vector.x = 0.0;
  retreat_vec.vector.y = 0.0;
  retreat_vec.vector.z = retreat_dist;
  retreat->setDirection(retreat_vec);
  task_ptr_->add(std::move(retreat));

  /// return stage.
  std::string return_pose_name = custom_return_pose;
  if (return_pose_name.empty()) {
    try {
      return_pose_name = this->get_parameter("return_pose_name").as_string();
    } catch (...) {
      return_pose_name = "";
    }
  }

  if (!return_pose_name.empty() || !filtered_joints.empty()) {
    auto return_stage = std::make_unique<mtc::stages::MoveTo>(
        "Return to Posture", pipeline_planner_);
    return_stage->setGroup(arm_group);

    if (!return_pose_name.empty()) {
      bool pose_exists = false;
      if (move_group_ptr_) {
        const std::vector<std::string>& named_targets =
            move_group_ptr_->getNamedTargets();
        pose_exists = (std::find(named_targets.begin(), named_targets.end(),
                                 return_pose_name) != named_targets.end());
      }

      if (pose_exists) {
        RCLCPP_INFO(this->get_logger(),
                    "MTC Task: Return goal set to named pose '%s'",
                    return_pose_name.c_str());
        return_stage->setGoal(return_pose_name);
      } else {
        RCLCPP_WARN(this->get_logger(),
                    "MTC Task: Named pose '%s' NOT FOUND in SRDF! Falling back "
                    "to initial joints.",
                    return_pose_name.c_str());
        return_stage->setGoal(filtered_joints);
      }

    } else {
      RCLCPP_INFO(
          this->get_logger(),
          "MTC Task: No named pose provided, returning to initial joints.");
      return_stage->setGoal(filtered_joints);
    }

    task_ptr_->add(std::move(return_stage));
  }
}

void ElevatorPressTaskNode::DoTask() {
  if (!task_ptr_) {
    RCLCPP_ERROR(this->get_logger(), "Fatal: task_ptr_ is null!");
    PublishStatus("fail");
    return;
  }

  try {
    task_ptr_->init();

    RCLCPP_INFO(this->get_logger(), "Task initialized, planning...");

    if (task_ptr_->plan(1)) {
      RCLCPP_INFO(this->get_logger(), "MTC planning succeeded!");

      auto& best_solution = *task_ptr_->solutions().front();
      task_ptr_->introspection().publishSolution(best_solution);

      bool require_approval =
          this->get_parameter("require_human_approval").as_bool();

      if (require_approval) {
        RCLCPP_WARN(
            this->get_logger(),
            "Trajectory published to RViz. Please inspect the animation.");
        RCLCPP_WARN(this->get_logger(),
                    " Waiting for human approval to execute on real robot...");

        approval_state_.store(ApprovalState::WAITING);

        while (approval_state_.load() == ApprovalState::WAITING &&
               rclcpp::ok()) {
          rclcpp::sleep_for(std::chrono::milliseconds(100));
        }

        if (approval_state_.load() == ApprovalState::REJECTED) {
          RCLCPP_ERROR(this->get_logger(),
                       "Task execution aborted by operator.");
          PublishStatus("fail");
          return;
        }
      }

      RCLCPP_INFO(this->get_logger(), "Executing the trajectory...");
      auto result = task_ptr_->execute(best_solution);

      if (result.val == moveit_msgs::msg::MoveItErrorCodes::SUCCESS) {
        RCLCPP_INFO(this->get_logger(),
                    "Task execution succeeded! Button pressed!");
        PublishStatus("success");
      } else {
        RCLCPP_ERROR(this->get_logger(),
                     "Task execution failed during movement. Initiating "
                     "recovery sequence.");

        // Execute synchronous recovery to home_pose
        if (move_group_ptr_) {
          RCLCPP_INFO(this->get_logger(),
                      "Planning recovery trajectory to home_pose...");

          move_group_ptr_->clearPoseTargets();
          move_group_ptr_->setNamedTarget("home_pose");

          moveit::planning_interface::MoveGroupInterface::Plan recovery_plan;
          if (move_group_ptr_->plan(recovery_plan) ==
              moveit::core::MoveItErrorCode::SUCCESS) {
            auto rec_result = move_group_ptr_->execute(recovery_plan);
            if (rec_result == moveit::core::MoveItErrorCode::SUCCESS) {
              GripperNamedTask("open");
              RCLCPP_INFO(this->get_logger(),
                          "Recovery to home_pose succeeded.");
            } else {
              RCLCPP_ERROR(this->get_logger(),
                           "Recovery execution failed! Manual intervention may "
                           "be required.");
            }
          } else {
            RCLCPP_ERROR(this->get_logger(),
                         "Recovery planning failed! Manual intervention may be "
                         "required.");
          }
        }

        PublishStatus("fail");
      }

    } else {
      // If planning fails, the robot hasn't moved yet. No recovery move is
      // needed.
      RCLCPP_ERROR(this->get_logger(), "MTC planning failed.");
      PublishStatus("fail");
    }

  } catch (const mtc::InitStageException& e) {
    RCLCPP_ERROR_STREAM(this->get_logger(),
                        "Initialization failed: " << e.what());

    task_ptr_->printState();
    PublishStatus("fail");
  } catch (const std::exception& e) {
    RCLCPP_ERROR_STREAM(this->get_logger(), "Unexpected error: " << e.what());
    PublishStatus("fail");
  }
}

void ElevatorPressTaskNode::PublishStatus(const std::string& status) {
  std::lock_guard<std::mutex> lock(status_mutex_);
  current_status_ = status;

  if (status == "fail" || status == "success") {
    status_hold_until_ = this->now() + rclcpp::Duration::from_seconds(1.0);
  } else {
    status_hold_until_ = this->now();
  }

  std_msgs::msg::String msg;
  msg.data = current_status_;
  status_pub_->publish(msg);
}

void ElevatorPressTaskNode::PoseArrayCallback(
    const geometry_msgs::msg::PoseArray::SharedPtr msg) {
  if (is_busy_.load()) return;
  std::lock_guard<std::mutex> lock(vision_mutex_);

  latest_pose_array_ = *msg;

  Eigen::AngleAxisd local_rotation(M_PI / 2.0, Eigen::Vector3d::UnitY());
  Eigen::Quaterniond q_offset(local_rotation);

  for (auto& pose : latest_pose_array_.poses) {
    Eigen::Quaterniond q_orig(pose.orientation.w, pose.orientation.x,
                              pose.orientation.y, pose.orientation.z);

    Eigen::Quaterniond q_new = q_orig * q_offset;
    q_new.normalize();

    pose.orientation.w = q_new.w();
    pose.orientation.x = q_new.x();
    pose.orientation.y = q_new.y();
    pose.orientation.z = q_new.z();
  }
}

void ElevatorPressTaskNode::VisionInfoCallback(
    const std_msgs::msg::String::SharedPtr msg) {
  if (is_busy_.load()) return;
  std::lock_guard<std::mutex> lock(vision_mutex_);

  try {
    latest_buttons_info_ = json::parse(msg->data);

    latest_pose_array_.poses.clear();

    if (latest_buttons_info_.contains("detections") &&
        latest_buttons_info_["detections"].is_array()) {
      for (const auto& det : latest_buttons_info_["detections"]) {
        geometry_msgs::msg::Pose pose;

        if (det.contains("base_pose")) {
          auto bp = det["base_pose"];
          pose.position.x = bp.value("x", 0.0);
          pose.position.y = bp.value("y", 0.0);
          pose.position.z = bp.value("z", 0.0);

          if (bp.contains("qw")) {
            pose.orientation.x = bp.value("qx", 0.0);
            pose.orientation.y = bp.value("qy", 0.0);
            pose.orientation.z = bp.value("qz", 0.0);
            pose.orientation.w = bp.value("qw", 1.0);
          } else {
            Eigen::Vector3d pos(pose.position.x, pose.position.y,
                                pose.position.z);

            Eigen::Vector3d z_axis(-pos.x(), -pos.y(), 0.0);

            if (z_axis.norm() < 1e-4) {
              z_axis = Eigen::Vector3d(-1.0, 0.0, 0.0);
            } else {
              z_axis.normalize();
            }

            Eigen::Vector3d x_axis(0.0, 0.0, 1.0);

            Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();

            Eigen::Matrix3d rot_mat;
            rot_mat.col(0) = x_axis;
            rot_mat.col(1) = y_axis;
            rot_mat.col(2) = z_axis;

            Eigen::Quaterniond q_final(rot_mat);
            q_final.normalize();
            pose.orientation.w = q_final.w();
            pose.orientation.x = q_final.x();
            pose.orientation.y = q_final.y();
            pose.orientation.z = q_final.z();
          }
        }

        latest_pose_array_.poses.push_back(pose);
      }
    }
  } catch (const std::exception& e) {
    RCLCPP_DEBUG(this->get_logger(), "JSON parse error: %s", e.what());
  }
}

std::string ElevatorPressTaskNode::ParseCommand(const std::string& raw_cmd) {
  std::string token = raw_cmd;
  token.erase(0, token.find_first_not_of(" \t\r\n"));
  token.erase(token.find_last_not_of(" \t\r\n") + 1);

  if (token.find("go ") == 0) token = token.substr(3);
  if (token.find("outside ") == 0) token = token.substr(8);
  if (token.find("inside ") == 0) token = token.substr(7);

  token.erase(0, token.find_first_not_of(" \t\r\n"));
  return token;
}

void ElevatorPressTaskNode::CommandCallback(
    const std_msgs::msg::String::SharedPtr msg) {
  if (is_busy_.load()) {
    RCLCPP_WARN(this->get_logger(), "Robot is busy. Ignoring command.");
    return;
  }

  std::string token = ParseCommand(msg->data);
  std::string target_label = token;
  std::string custom_return_pose = "";

  if (token.find("joint1_deg") == std::string::npos) {
    size_t space_pos = token.find(' ');
    if (space_pos != std::string::npos) {
      target_label = token.substr(0, space_pos);
      custom_return_pose = token.substr(space_pos + 1);

      custom_return_pose.erase(0,
                               custom_return_pose.find_first_not_of(" \t\r\n"));
      custom_return_pose.erase(custom_return_pose.find_last_not_of(" \t\r\n") +
                               1);

      RCLCPP_INFO(this->get_logger(), "Parsed dynamic return pose: '%s'",
                  custom_return_pose.c_str());
    }
  }

  RCLCPP_INFO_STREAM(
      this->get_logger(),
      "CommandCallback: " << target_label << ", raw data: " << msg->data);
  if (move_group_ptr_) {
    const std::vector<std::string>& named_targets =
        move_group_ptr_->getNamedTargets();

    if (std::find(named_targets.begin(), named_targets.end(), target_label) !=
        named_targets.end()) {
      RCLCPP_INFO(this->get_logger(),
                  "Found named target '%s' in SRDF. Executing...",
                  target_label.c_str());
      ExecuteNamedPoseTask(target_label);
      return;
    }
  }

  if (target_label.find("joint1_deg") == 0) {
    try {
      double j1_deg = std::stod(target_label.substr(11));

      std::map<std::string, double> single_joint = {
          {"Joint1", j1_deg * M_PI / 180.0}};

      ExecuteJointTargetTask(single_joint, "adjust_joint_1");
      return;
    } catch (...) {
      RCLCPP_ERROR(this->get_logger(), "Failed to parse joint1_deg value.");
      PublishStatus("fail");
      return;
    }
  }

  geometry_msgs::msg::Pose target_pose;
  bool found = false;

  {
    std::lock_guard<std::mutex> lock(vision_mutex_);
    if (latest_pose_array_.poses.empty()) {
      RCLCPP_WARN(this->get_logger(), "PoseArray is empty.");
      PublishStatus("fail");
      return;
    }

    // try {
    //   size_t idx = std::stoul(target_label);
    //   if (idx < latest_pose_array_.poses.size()) {
    //     target_pose = latest_pose_array_.poses[idx];
    //     found = true;
    //   }
    // } catch (...) {
    // }

    if (!found && latest_buttons_info_.contains("detections") &&
        latest_buttons_info_["detections"].is_array()) {
      const auto& detections = latest_buttons_info_["detections"];
      for (size_t i = 0; i < detections.size(); ++i) {
        if (detections[i].contains("cls")) {
          if (detections[i]["cls"].get<std::string>() == target_label) {
            if (i < latest_pose_array_.poses.size()) {
              target_pose = latest_pose_array_.poses[i];
              found = true;
              break;
            }
          }
        }
      }
    }
  }

  if (!found) {
    RCLCPP_WARN(this->get_logger(), "Target '%s' not found.",
                target_label.c_str());
    PublishStatus("fail");
    return;
  }

  Eigen::Vector3d target_xyz(target_pose.position.x, target_pose.position.y,
                             target_pose.position.z);
  Eigen::Quaterniond target_quat(
      target_pose.orientation.w, target_pose.orientation.x,
      target_pose.orientation.y, target_pose.orientation.z);
  if (msg->data.find("inside") != std::string::npos) {
    std::vector<double> indoor_comp_xyz;
    try {
      indoor_comp_xyz =
          this->get_parameter("indoor_comp_xyz").as_double_array();
    } catch (const rclcpp::exceptions::ParameterNotDeclaredException& e) {
      indoor_comp_xyz = {0.0, 0.0, -0.03};
      RCLCPP_WARN(this->get_logger(),
                  "Parameter 'indoor_comp_xyz' not found, using default: "
                  "[0, 0, -0.03]");
    }
    target_xyz.x() += indoor_comp_xyz[0];
    target_xyz.y() += indoor_comp_xyz[1];
    target_xyz.z() += indoor_comp_xyz[2];
    // target_xyz.z() -= 0.01;
    RCLCPP_INFO_STREAM(
        this->get_logger(),
        "target_xyz: " << target_xyz << " comp z :" << indoor_comp_xyz[2]);

    if (msg->data.find("1") != std::string::npos) {
      press_dist_ += 0.01;
    }
  }

  // if (std::abs(target_quat.w() - 1.0) < 1e-5 &&
  //     target_quat.vec().norm() < 1e-5) {
  //   Eigen::Matrix3d rotation_matrix;
  //   rotation_matrix.col(0) = Eigen::Vector3d(0, 0, 1);
  //   rotation_matrix.col(1) = Eigen::Vector3d(0, -1, 0);
  //   rotation_matrix.col(2) = Eigen::Vector3d(-1, 0, 0);
  //   target_quat = Eigen::Quaterniond(rotation_matrix);
  // }

  latest_button_pose_ = Eigen::Translation3d(target_xyz) * target_quat;
  has_valid_pose_.store(true);
  is_busy_.store(true);
  PublishStatus("executing");

  bool enable_button_vis = true;
  this->get_parameter("enable_button_visualization", enable_button_vis);
  if (enable_button_vis) VisualizeButton();

  std::thread([this, custom_return_pose]() {
    try {
      SetupTask(custom_return_pose);
      has_valid_task_.store(true);
      DoTask();
    } catch (const std::exception& e) {
      RCLCPP_ERROR(this->get_logger(), "Fatal Exception in Task Thread: %s",
                   e.what());
      PublishStatus("fail");
    } catch (...) {
      RCLCPP_ERROR(this->get_logger(),
                   "Unknown Fatal Exception in Task Thread!");
      PublishStatus("fail");
    }

    is_busy_.store(false);
    has_valid_pose_.store(false);
    has_valid_task_.store(false);
  }).detach();
}

void ElevatorPressTaskNode::ExecuteJointTargetTask(
    const std::map<std::string, double>& target_joints,
    const std::string& task_name) {
  is_busy_.store(true);
  PublishStatus("executing");
  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Starting MoveGroup joint task: " << task_name);

  std::thread([this, target_joints, task_name]() {
    try {
      if (!move_group_ptr_) {
        RCLCPP_ERROR(this->get_logger(),
                     "MoveGroupInterface is not initialized!");
        PublishStatus("fail");
        is_busy_.store(false);
        return;
      }

      move_group_ptr_->clearPoseTargets();
      move_group_ptr_->setJointValueTarget(target_joints);

      moveit::planning_interface::MoveGroupInterface::Plan my_plan;
      bool success = (move_group_ptr_->plan(my_plan) ==
                      moveit::core::MoveItErrorCode::SUCCESS);

      if (success) {
        RCLCPP_INFO(this->get_logger(), "MoveGroup planning succeeded for: %s",
                    task_name.c_str());

        auto result = move_group_ptr_->execute(my_plan);

        if (result == moveit::core::MoveItErrorCode::SUCCESS) {
          RCLCPP_INFO(this->get_logger(), "MoveGroup execution succeeded.");
          PublishStatus("success");
        } else {
          RCLCPP_ERROR(this->get_logger(), "MoveGroup execution failed.");
          PublishStatus("fail");
        }
      } else {
        RCLCPP_ERROR(this->get_logger(), "MoveGroup planning failed.");
        PublishStatus("fail");
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR_STREAM(this->get_logger(),
                          "MoveGroup thread threw an exception: " << e.what());
      PublishStatus("fail");
    } catch (...) {
      RCLCPP_ERROR(this->get_logger(),
                   "Unknown fatal error in MoveGroup thread!");
      PublishStatus("fail");
    }

    is_busy_.store(false);
  }).detach();
}

void ElevatorPressTaskNode::ExecuteNamedPoseTask(
    const std::string& target_pose_name) {
  is_busy_.store(true);
  PublishStatus("executing");
  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Starting MoveGroup task for pose: " << target_pose_name);

  std::thread([this, target_pose_name]() {
    try {
      move_group_ptr_->setNamedTarget(target_pose_name);

      moveit::planning_interface::MoveGroupInterface::Plan my_plan;
      bool success = (move_group_ptr_->plan(my_plan) ==
                      moveit::core::MoveItErrorCode::SUCCESS);

      if (success) {
        RCLCPP_INFO(this->get_logger(), "Plan found for %s. Executing...",
                    target_pose_name.c_str());

        auto exec_result = move_group_ptr_->execute(my_plan);
        if (exec_result == moveit::core::MoveItErrorCode::SUCCESS) {
          if (target_pose_name == "home_pose") {
            GripperNamedTask("open");
          }
          PublishStatus("success");
        } else {
          PublishStatus("fail");
        }
      } else {
        PublishStatus("fail");
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR(this->get_logger(), "Exception in MoveGroup thread: %s",
                   e.what());
      PublishStatus("fail");
    }

    is_busy_.store(false);
  }).detach();
}

void ElevatorPressTaskNode::GripperNamedTask(const std::string& target_name) {
  RCLCPP_INFO_STREAM(this->get_logger(),
                     "Executing Gripper task: " << target_name);

  gripper_group_ptr_->setNamedTarget(target_name);

  moveit::planning_interface::MoveGroupInterface::Plan gripper_plan;
  if (gripper_group_ptr_->plan(gripper_plan) ==
      moveit::core::MoveItErrorCode::SUCCESS) {
    gripper_group_ptr_->execute(gripper_plan);
    RCLCPP_INFO(this->get_logger(), "Gripper closed successfully.");
  } else {
    RCLCPP_WARN(this->get_logger(), "Failed to plan gripper closing.");
  }
}

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);

  auto mtc_node = std::make_shared<ElevatorPressTaskNode>(options);
  mtc_node->InitPlanners();
  std::thread([mtc_node]() {
    rclcpp::sleep_for(std::chrono::seconds(2));
    mtc_node->InitStaticEnvironment();
  }).detach();

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(mtc_node);

  RCLCPP_INFO(mtc_node->get_logger(),
              "Node is ready. Waiting for button pose messages...");
  executor.spin();
  rclcpp::shutdown();
  return 0;
}