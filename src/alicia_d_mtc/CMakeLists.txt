cmake_minimum_required(VERSION 3.8)
project(alicia_d_mtc)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_task_constructor_core REQUIRED)
find_package(alicia_d_descriptions REQUIRED)
find_package(alicia_d_moveit REQUIRED)
find_package(tf2 REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(moveit_task_constructor_msgs REQUIRED)

# Add executable
add_executable(elevator_press_mtc_node src/elevator_press_mtc_node.cpp)

target_include_directories(elevator_press_mtc_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(elevator_press_mtc_node PUBLIC c_std_99 cxx_std_17)  # Require C++17

# Link dependencies
ament_target_dependencies(
  elevator_press_mtc_node
  "rclcpp"
  "rclcpp_action"
  "geometry_msgs"
  "shape_msgs"
  "moveit_msgs"
  "moveit_task_constructor_core"
  "moveit_task_constructor_msgs"
  "alicia_d_descriptions"
  "alicia_d_moveit"
  "tf2"
  "moveit_ros_planning_interface"
)

# Install executable
install(TARGETS elevator_press_mtc_node
  DESTINATION lib/${PROJECT_NAME})

# 安装 launch 文件夹
install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME}
)
install(PROGRAMS
  scripts/mock_press_button_task.py
  scripts/mock_vision.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
