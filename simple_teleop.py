# simple_teleop.py
import sys
import time
import logging
import argparse

# Import the controller classes from your provided files
from gello_control import GelloController
from ur_control import ArmController

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])

def main():
    """
    A simple, pure teleoperation script for controlling a UR5/Robotiq arm
    with a Gello device.
    """
    logger = logging.getLogger("SimpleTeleop")

    parser = argparse.ArgumentParser(description="Gello Pure Teleoperation Control Program")
    parser.add_argument("--config", type=str, default="ur_gripper_config.json",
                        help="Path to the UR5 and Robotiq gripper configuration file.")
    parser.add_argument("--gello-port", type=str, default="/dev/ttyUSB0",
                        help="Serial port path for the Gello controller (e.g., /dev/ttyUSB0 or COM3).")
    args = parser.parse_args()

    robot: ArmController | None = None
    gello: GelloController | None = None

    try:
        # --- 1. Initialize and connect the Arm Controller ---
        logger.info(f"Initializing robot arm from config: '{args.config}'")
        robot = ArmController(ur_gripper_config_path=args.config)

        logger.info("Connecting to robot and gripper...")
        if not robot.connect():
            raise RuntimeError("Failed to connect to the robot or gripper. Check connections and configuration.")
        logger.info("Robot and gripper connected successfully.")

        # --- 2. Get initial state to calibrate Gello ---
        logger.info("Reading initial joint state from the robot...")
        initial_obs = robot.read_joint_state()
        initial_joints = initial_obs.get('joint_state')

        if initial_joints is None or len(initial_joints) != 7:
            raise RuntimeError(f"Failed to get a valid 7-DOF initial joint state. Received: {initial_joints}")
        
        logger.info(f"Initial joint state captured: {[f'{j:.3f}' for j in initial_joints]}")

        # --- 3. Initialize and connect the Gello Controller ---
        logger.info(f"Initializing Gello controller on port: {args.gello_port}")
        gello = GelloController(port=args.gello_port, start_joints=initial_joints)

        logger.info("Connecting to Gello device...")
        if not gello.connect():
            raise RuntimeError("Failed to connect to the Gello device. Check the port and connection.")
        logger.info("Gello controller connected and calibrated.")

        # --- 4. Main Teleoperation Loop ---
        print("\n" + "="*50)
        print("✅ Teleoperation is LIVE! Move the Gello to control the robot.")
        print("   Press Ctrl+C to exit gracefully.")
        print("="*50 + "\n")

        last_log_time = time.time()
        while True:
            # a. Get current robot state
            current_obs = robot.read_joint_state()

            # b. Get desired action from Gello based on the current state
            action = gello.get_action(current_obs)

            # c. If action is valid, execute it on the robot
            if action is not None:
                robot.execute_action(action)
            else:
                logger.warning("Gello did not return a valid action.")

            # d. Log status periodically to avoid flooding the console
            current_time = time.time()
            if current_time - last_log_time > 0.5:
                arm_pos = current_obs.get('joint_state', [0]*7)
                log_message = (
                    f"Controlling... | Arm J1: {arm_pos[0]:.3f} | "
                    f"Gripper: {arm_pos[6]:.3f} rad"
                )
                sys.stdout.write('\r' + log_message + ' ' * 10) # Add padding
                sys.stdout.flush()
                last_log_time = current_time

            # Maintain a control frequency close to the robot's servoing rate
            time.sleep(0.008)

    except KeyboardInterrupt:
        logger.info("\nCtrl+C detected. Shutting down gracefully...")
    except (RuntimeError, ValueError) as e:
        logger.error(f"A critical error occurred: {e}")
    except Exception as e:
        logger.critical(f"An unexpected error occurred: {e}", exc_info=True)
    finally:
        # --- 5. Cleanup and Disconnect ---
        logger.info("Initiating shutdown sequence...")
        if gello:
            gello.disconnect()
        if robot:
            robot.disconnect()
        
        sys.stdout.write('\n') # Move to a new line after the status line
        logger.info("Application has been shut down.")

if __name__ == '__main__':
    main()