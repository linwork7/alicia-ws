cmake_minimum_required(VERSION 3.22)
project(alicia_d_moveit)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)

ament_package()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/launch")
  install(
    DIRECTORY launch
    DESTINATION share/${PROJECT_NAME}
    PATTERN "setup_assistant.launch" EXCLUDE)
endif()

install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
install(FILES .setup_assistant DESTINATION share/${PROJECT_NAME})

# Install Python scripts
install(PROGRAMS
  # scripts/move_alicia.py
  DESTINATION lib/${PROJECT_NAME}
)

# 添加可执行文件
add_executable(move_alicia src/move_alicia.cpp)
ament_target_dependencies(move_alicia rclcpp moveit_ros_planning_interface)

# 安装指令，确保 ros2 run 能找到它
install(TARGETS move_alicia
  DESTINATION lib/${PROJECT_NAME}
)