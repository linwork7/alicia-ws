#!/usr/bin/env python3

import sys
import rclpy
from moveit.planning import MoveItPy

def main():
    # Check if the user entered a target pose name in the command line
    # sys.argv[0] is the script name itself, sys.argv[1] is the first argument
    if len(sys.argv) < 2:
        print(" Error: Missing target pose name!")
        print("Usage example: python3 move_alicia.py grab_ready")
        print("If the name contains spaces, please use quotes: python3 move_alicia.py \"indoor panel\"")
        return

    # Get the first argument from the terminal as the target pose
    target_pose_name = sys.argv[1]

    # Initialize the ROS 2 node
    rclpy.init()

    # Instantiate MoveItPy (it automatically connects to MoveIt action servers and topics in the background)
    robot = MoveItPy(node_name="alicia_move_script")
    
    # 1. Get the planning component for the Alicia arm
    # The name "Alicia" must exactly match the group="Alicia" defined in your SRDF file
    alicia_arm = robot.get_planning_component("Alicia")

    # 2. Set the starting state for motion planning to the robot's current actual state
    alicia_arm.set_start_state_to_current_state()

    # 3. Set the goal state to the input value we just received from the terminal
    alicia_arm.set_goal_state(configuration_name=target_pose_name)

    print(f"Planning to move to the '{target_pose_name}' pose...")

    # 4. Perform motion planning
    plan_result = alicia_arm.plan()

    # 5. If planning is successful, execute the trajectory
    if plan_result:
        print("Planning successful! Starting to move the arm...")
        # Execute the trajectory and wait for the action to complete
        robot.execute(plan_result.trajectory, controllers=[])
        print("Movement complete!")
    else:
        print(f"Planning failed! Please check:\n1. Whether the goal position causes a collision\n2. Whether the SRDF state name '{target_pose_name}' is spelled correctly")

    # Shutdown the node
    rclpy.shutdown()

if __name__ == '__main__':
    main()