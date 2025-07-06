# 文件名: ur_control.py (最终修正版)

#!/usr/bin/env python3
# coding=utf-8

"""
机械臂控制类 (最终修正版)
封装UR5 RTDE和Robotiq夹爪SDK，提供简单的接口用于数据采集。
修正了夹爪的激活逻辑，明确调用 activate(auto_calibrate=False) 来跳过物理校准。
"""

import sys
import time
import logging
import numpy as np
import json
from typing import Dict, Any, Optional

try:
    from rtde_receive import RTDEReceiveInterface
    # 导入你项目本地的 RobotiqGripper
    from robotiq_gripper import RobotiqGripper
except ImportError:
    RTDEReceiveInterface = None
    RobotiqGripper = None

class ArmController:
    """
    机械臂控制类，用于简化与UR5机械臂和Robotiq夹爪的交互。
    """
    MAX_GRIPPER_ANGLE_RAD = 0.8

    def __init__(self, ur_gripper_config_path: str = "ur_gripper_config.json", debug_mode: bool = False):
        self.logger = logging.getLogger("ArmController")
        if debug_mode:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        self.logger.info(f"初始化UR5机械臂和Robotiq夹爪控制器，从配置文件 '{ur_gripper_config_path}' 读取配置。")
        
        self.ur5_ip: Optional[str] = None
        self.gripper_ip: Optional[str] = None
        self.gripper_port: Optional[int] = None
        if not self._load_ur_gripper_config(ur_gripper_config_path):
            raise ValueError(f"无法从配置文件 '{ur_gripper_config_path}' 加载UR5和夹爪的配置。")

        self.rtde_receive: Optional[RTDEReceiveInterface] = None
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
        except Exception as e:
            self.logger.error(f"加载机器人配置时发生未知错误: {e}")
            return False

    def connect(self) -> bool:
        """
        连接到机械臂和夹爪。
        夹爪的激活逻辑已被修正，明确调用 activate(auto_calibrate=False) 来跳过物理校准。
        """
        if self.is_connected: return True
        if RTDEReceiveInterface is None or RobotiqGripper is None:
            self.logger.error("RTDE或Robotiq Gripper库未安装或导入失败，无法连接。")
            return False
        
        try:
            # --- 1. 连接 UR5 机械臂 ---
            self.logger.info(f"正在连接UR5机械臂 ({self.ur5_ip})...")
            self.rtde_receive = RTDEReceiveInterface(self.ur5_ip)
            if not self.rtde_receive.isConnected():
                self.logger.error("UR5 RTDE连接失败。")
                return False
            self.logger.info("UR5 RTDE连接成功。")

            # --- 2. 连接并初始化 Robotiq 夹爪 ---
            self.logger.info(f"正在连接Robotiq夹爪 ({self.gripper_ip}:{self.gripper_port})...")
            self.gripper = RobotiqGripper()
            self.gripper.connect(hostname=self.gripper_ip, port=self.gripper_port)
            
            # --- FINAL CORRECTED BLOCK ---
            # 明确调用 activate 并将 auto_calibrate 设置为 False
            self.logger.info("正在激活夹爪 (auto_calibrate=False)...")
            self.gripper.activate(auto_calibrate=False)
            
            # 等待激活过程完成
            time.sleep(1.5) # 给夹爪足够的时间来完成逻辑激活

            # 检查最终状态
            if not self.gripper.is_active():
                self.logger.error("夹爪激活失败。请检查夹爪电源、连接和URCap设置。")
                return False
                
            self.logger.info("夹爪已成功激活，并跳过了物理校准。")
            # --- END OF CORRECTED BLOCK ---

            self.is_connected = True
        except Exception as e:
            self.logger.error(f"连接UR5机械臂或Robotiq夹爪时出错: {e}", exc_info=True)
            self.is_connected = False
            
        return self.is_connected

    def disconnect(self) -> None:
        if not self.is_connected: return
        self.logger.info("断开机械臂和夹爪连接")
        try:
            if self.gripper: self.gripper.stop()
            if self.rtde_receive: self.rtde_receive.disconnect()
            if self.gripper: self.gripper.disconnect()
        except Exception as e:
            self.logger.error(f"断开连接时出错: {e}")
        finally:
            self.is_connected = False
            self.rtde_receive = None
            self.gripper = None
    
    def read_joint_state(self) -> Dict[str, Any]:
        if not self.is_connected:
            self.logger.warning("机械臂或夹爪未连接，无法读取状态")
            return {'joint_state': np.zeros(7, dtype=float), 'timestamp': time.time()}
        try:
            joint_positions = self.rtde_receive.getActualQ()
            gripper_position_raw = self.gripper.get_current_position()
            timestamp = time.time()
            if joint_positions is None or gripper_position_raw is None:
                self.logger.warning("未能获取UR5或夹爪位置数据。")
                return {'joint_state': np.zeros(7, dtype=float), 'timestamp': timestamp}
            gripper_angle_rad = (gripper_position_raw / 255.0) * self.MAX_GRIPPER_ANGLE_RAD
            full_joint_state = list(joint_positions) + [gripper_angle_rad]
            return {'joint_state': np.array(full_joint_state, dtype=float), 'timestamp': timestamp}
        except Exception as e:
            self.logger.error(f"读取UR5/夹爪状态时出错: {e}")
            return {'joint_state': np.zeros(7, dtype=float), 'timestamp': time.time()}