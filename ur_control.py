# ur_control.py (最终修正版)

import sys
import time
import logging
import numpy as np
import json
from typing import Dict, Any, Optional

try:
    from rtde_receive import RTDEReceiveInterface
    from rtde_control import RTDEControlInterface
    # 假设 robotiq_gripper.py 与此文件在同一项目路径下或已安装
    from robotiq_gripper import RobotiqGripper
except ImportError as e:
    logging.getLogger().critical(f"依赖库导入失败: {e}。请确保 rtde_receive, rtde_control, 和你提供的 robotiq_gripper.py 都在Python路径中。")
    sys.exit(1)

class ArmController:
    """
    机械臂控制类，用于简化与UR5机械臂和Robotiq夹爪的交互。
    """
    MAX_GRIPPER_ANGLE_RAD = 0.8  # Robotiq 2F-85 大约是 0.8 rad

    def __init__(self, ur_gripper_config_path: str = "ur_gripper_config.json", debug_mode: bool = False):
        self.logger = logging.getLogger("ArmController")
        
        if not self.logger.handlers:
            self.logger.propagate = False
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(processName)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        
        if debug_mode:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)
            
        self.logger.info(f"初始化UR5机械臂和Robotiq夹爪控制器，从配置文件 '{ur_gripper_config_path}' 读取配置。")
        
        self.ur5_ip: Optional[str] = None
        self.gripper_ip: Optional[str] = None
        self.gripper_port: Optional[int] = None
        if not self._load_ur_gripper_config(ur_gripper_config_path):
            raise ValueError(f"无法从配置文件 '{ur_gripper_config_path}' 加载UR5和夹爪的配置。")

        self.rtde_receive: Optional[RTDEReceiveInterface] = None
        self.rtde_control: Optional[RTDEControlInterface] = None
        self.gripper: Optional[RobotiqGripper] = None
        self.is_connected = False
        
    def _load_ur_gripper_config(self, config_path: str) -> bool:
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                robot_config = json.load(f)
            self.ur5_ip = robot_config.get("ur5_ip")
            self.gripper_ip = robot_config.get("gripper_ip")
            self.gripper_port = robot_config.get("gripper_port")
            if not all([self.ur5_ip, self.gripper_ip, self.gripper_port is not None]): 
                self.logger.error("配置文件缺少必要的IP/端口信息 (ur5_ip, gripper_ip, gripper_port)。")
                return False
            self.logger.info(f"成功加载UR5和夹爪配置: UR5 IP={self.ur5_ip}, Gripper IP={self.gripper_ip}, Port={self.gripper_port}")
            return True
        except (FileNotFoundError, json.JSONDecodeError) as e:
            self.logger.error(f"加载机器人配置文件 '{config_path}' 时出错: {e}")
            return False
        except Exception as e:
            self.logger.error(f"加载机器人配置时发生未知错误: {e}", exc_info=True)
            return False

    def connect(self) -> bool:
        if self.is_connected: return True
        
        try:
            self.logger.info(f"正在连接UR5机械臂 ({self.ur5_ip})...")
            self.rtde_receive = RTDEReceiveInterface(self.ur5_ip)
            self.rtde_control = RTDEControlInterface(self.ur5_ip)
            if not self.rtde_receive.isConnected() or not self.rtde_control.isConnected():
                self.logger.error("UR5 RTDE连接失败。请检查IP地址是否正确，机器人是否处于远程控制模式。")
                return False
            self.logger.info("UR5 RTDE连接成功。")

            self.logger.info(f"正在连接Robotiq夹爪 ({self.gripper_ip}:{self.gripper_port})...")
            self.gripper = RobotiqGripper()
            self.gripper.connect(hostname=self.gripper_ip, port=self.gripper_port)
            self.logger.info("正在激活夹爪 (auto_calibrate=False)...")
            self.gripper.activate(auto_calibrate=False)
            time.sleep(1.5)
            if not self.gripper.is_active():
                self.logger.error("夹爪激活失败。")
                return False
            self.logger.info("夹爪已成功激活。")

            self.is_connected = True
        except Exception as e:
            self.logger.error(f"连接UR5机械臂或Robotiq夹爪时出错: {e}", exc_info=True)
            self.is_connected = False
            
        return self.is_connected

    def disconnect(self) -> None:
        if not self.is_connected: return
        self.logger.info("断开机械臂和夹爪连接...")
        try:
            if self.rtde_control and self.rtde_control.isConnected():
                self.logger.info("正在停止机器人伺服和脚本...")
                self.rtde_control.servoStop()
                self.rtde_control.stopScript()
            
            # ### MODIFICATION 1 ###
            # RobotiqGripper 类没有 .stop() 方法，直接移除该调用。
            # if self.gripper: self.gripper.stop() # <-- 此行被删除

            if self.rtde_receive: self.rtde_receive.disconnect()
            if self.rtde_control: self.rtde_control.disconnect()
            if self.gripper: self.gripper.disconnect()
        except Exception as e:
            self.logger.error(f"断开连接时出错: {e}")
        finally:
            self.is_connected = False
            self.rtde_receive = None
            self.rtde_control = None
            self.gripper = None
            self.logger.info("连接已安全断开。")
    
    def read_joint_state(self) -> Dict[str, Any]:
        if not self.is_connected:
            self.logger.warning("机械臂或夹爪未连接，无法读取状态。返回零向量。")
            return {'joint_state': np.zeros(7, dtype=np.float64), 'timestamp': time.time()}
        try:
            timestamp = time.time()
            joint_positions = self.rtde_receive.getActualQ()
            gripper_position_raw = self.gripper.get_current_position()
            
            if joint_positions is None or gripper_position_raw is None:
                self.logger.warning("未能获取UR5或夹爪位置数据，可能连接暂时中断。")
                return {'joint_state': np.zeros(7, dtype=np.float64), 'timestamp': timestamp}
            
            gripper_angle_rad = (gripper_position_raw / 255.0) * self.MAX_GRIPPER_ANGLE_RAD
            
            full_joint_state = list(joint_positions) + [gripper_angle_rad]
            return {'joint_state': np.array(full_joint_state, dtype=np.float64), 'timestamp': timestamp}
        except Exception as e:
            self.logger.error(f"读取UR5/夹爪状态时出错: {e}")
            return {'joint_state': np.zeros(7, dtype=np.float64), 'timestamp': time.time()}

    def execute_action(self, action: np.ndarray, dt: float = 0.008, lookahead_time: float = 0.1, gain: int = 300) -> bool:
        if not self.is_connected or self.rtde_control is None or self.gripper is None:
            self.logger.warning("机械臂未连接，无法执行动作。")
            return False

        if not isinstance(action, np.ndarray) or action.shape != (7,):
            self.logger.error(f"动作格式错误，需要7维的numpy数组，但收到了{type(action)}，形状为{action.shape if isinstance(action, np.ndarray) else 'N/A'}。")
            return False

        try:
            robot_joints_target = action[:6]
            gripper_angle_target = action[6]
            
            # --- 执行机器人关节动作 ---
            speed = 0.0 
            acceleration = 0.0
            self.rtde_control.servoJ(
                list(robot_joints_target),
                speed,
                acceleration,
                dt,
                lookahead_time,
                gain
            )

            # --- 执行夹爪动作 ---
            gripper_pos_target = int((gripper_angle_target / self.MAX_GRIPPER_ANGLE_RAD) * 255)
            gripper_pos_target = np.clip(gripper_pos_target, 0, 255)
            
            # ### MODIFICATION 2 ###
            # 将关键字参数 'pos=' 移除，因为 move 方法的第一个参数是位置参数。
            self.gripper.move(gripper_pos_target, speed=255, force=100)
            
            return True
        except Exception as e:
            self.logger.error(f"执行动作时出错: {e}", exc_info=False) 
            return False