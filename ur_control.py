#!/usr/bin/env python3
# coding=utf-8

"""
机械臂控制类
封装UR5 RTDE和Robotiq夹爪SDK，提供简单的接口用于数据采集
"""

import os
import sys
import time
import logging
import numpy as np
import json # 导入json模块
from typing import Dict, List, Tuple, Optional, Any, Union

# 导入UR5和Robotiq夹爪相关的库
try:
    from rtde_receive import RTDEReceiveInterface
    from robotiq_gripper import RobotiqGripper
except ImportError:
    raise ImportError("无法导入UR5 RTDE或Robotiq Gripper库，请确保已安装rtde_python_package和robotiq_gripper")

class ArmController:
    """
    机械臂控制类，用于简化与UR5机械臂和Robotiq夹爪的交互
    主要功能：连接/断开连接、读取关节角度
    """

    # 假设夹爪完全关闭时对应的弧度值
    # 请根据您的实际夹爪开合范围和需求调整此值
    # 0 弧度表示夹爪全开，MAX_GRIPPER_ANGLE_RAD 弧度表示夹爪全关。
    # 这个值是一个示例，可能需要通过实验确定。
    MAX_GRIPPER_ANGLE_RAD = 0.8  # 例如，约为 45 度

    def __init__(self, ur_gripper_config_path: str = "ur_gripper_config.json", debug_mode: bool = False):
        """
        初始化机械臂控制器
        参数:
            ur_gripper_config_path: 包含UR5和夹爪IP配置的JSON文件路径
            debug_mode: 是否启用调试模式 (主要影响日志输出)
        """
        self.logger = logging.getLogger("ArmController")
        if debug_mode:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)
            
        # 配置日志处理器，如果还没有的话
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        self.logger.info(f"初始化UR5机械臂和Robotiq夹爪控制器，从配置文件 '{ur_gripper_config_path}' 读取配置。")
        
        self.ur5_ip: Optional[str] = None
        self.gripper_ip: Optional[str] = None
        self.gripper_port: Optional[int] = None

        # 加载UR和夹爪的配置
        if not self._load_ur_gripper_config(ur_gripper_config_path):
            raise ValueError(f"无法从配置文件 '{ur_gripper_config_path}' 加载UR5和夹爪的配置。请检查配置文件路径和内容。")

        self.rtde_receive: Optional[RTDEReceiveInterface] = None
        self.gripper: Optional[RobotiqGripper] = None
        
        # 状态变量
        self.is_connected = False
        
    def _load_ur_gripper_config(self, config_path: str) -> bool:
        """
        从JSON配置文件中加载UR5和夹爪的配置。
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                robot_config = json.load(f)
            
            if not isinstance(robot_config, dict):
                self.logger.error(f"配置文件 '{config_path}' 格式不正确，预期为字典。")
                return False

            self.ur5_ip = robot_config.get("ur5_ip")
            self.gripper_ip = robot_config.get("gripper_ip")
            self.gripper_port = robot_config.get("gripper_port")

            # gripper_port可以是0，所以不能用bool(gripper_port)判断，用is not None
            if not all([self.ur5_ip, self.gripper_ip, self.gripper_port is not None]): 
                self.logger.error(f"配置文件 '{config_path}' 缺少必要的IP/端口信息 (ur5_ip, gripper_ip, gripper_port)。")
                return False
            
            self.logger.info(f"成功加载UR5和夹爪配置: UR5 IP={self.ur5_ip}, Gripper IP={self.gripper_ip}, Port={self.gripper_port}")
            return True

        except FileNotFoundError:
            self.logger.error(f"配置文件未找到: {config_path}")
            return False
        except json.JSONDecodeError as e:
            self.logger.error(f"解析配置文件 '{config_path}' 失败，请检查JSON格式: {e}")
            return False
        except Exception as e:
            self.logger.error(f"加载机器人配置时发生未知错误: {e}")
            return False

    def connect(self) -> bool:
        """
        连接到机械臂和夹爪
        
        返回:
            连接是否成功
        """
        if not all([self.ur5_ip, self.gripper_ip, self.gripper_port is not None]):
            self.logger.error("UR5或夹爪IP/端口未从配置文件中加载，无法连接。请检查初始化参数和配置文件。")
            self.is_connected = False
            return False

        self.logger.info(f"正在连接UR5机械臂 ({self.ur5_ip})...")
        try:
            self.rtde_receive = RTDEReceiveInterface(self.ur5_ip)
            if not self.rtde_receive.isConnected():
                self.logger.error("UR5 RTDE连接失败。")
                self.is_connected = False
                return False
            self.logger.info("UR5 RTDE连接成功。")

            self.logger.info(f"正在连接Robotiq夹爪 ({self.gripper_ip}:{self.gripper_port})...")
            self.gripper = RobotiqGripper()
            self.gripper.connect(hostname=self.gripper_ip, port=self.gripper_port)
            self.gripper.activate() # 激活夹爪
            
            # 等待夹爪激活完成
            time.sleep(1) 

            self.logger.info("Robotiq夹爪连接并激活完成。")
            self.is_connected = True
        except Exception as e:
            self.logger.error(f"连接UR5机械臂或Robotiq夹爪时出错: {e}")
            self.is_connected = False
            
        return self.is_connected
    
    def disconnect(self) -> None:
        """
        断开与机械臂和夹爪的连接
        """
        if self.is_connected:
            self.logger.info("断开机械臂和夹爪连接")
            try:
                if self.rtde_receive:
                    self.rtde_receive.disconnect()
                    self.logger.info("UR5 RTDE已断开。")
                if self.gripper:
                    self.gripper.disconnect()
                    self.logger.info("Robotiq夹爪已断开。")
            except Exception as e:
                self.logger.error(f"断开连接时出错: {e}")
            finally:
                self.is_connected = False
    
    def read_joint_state(self) -> Dict[str, Any]:
        """
        读取机械臂关节角度和夹爪角度
        
        返回:
            包含状态数据的字典:
            - 'joint_state': 7维数组，包含6个UR5关节角度和夹爪角度（弧度）
            - 'timestamp': 数据时间戳（秒）
        """
        if not self.is_connected:
            self.logger.warning("机械臂或夹爪未连接，无法读取状态")
            return {
                'joint_state': np.zeros(7),
                'timestamp': time.time()
            }
        
        try:
            # 获取UR5关节角度 (6个关节，单位：弧度)
            joint_positions = self.rtde_receive.getActualQ()
            if joint_positions is None:
                self.logger.warning("未能获取UR5关节位置，可能连接中断或数据为空。")
                return {
                    'joint_state': np.zeros(7),
                    'timestamp': time.time()
                }

            # 获取Robotiq夹爪位置 (0=全开, 255=全关)
            gripper_position_raw = self.gripper.get_current_position()
            if gripper_position_raw is None:
                self.logger.warning("未能获取Robotiq夹爪位置，可能连接中断或数据为空。")
                return {
                    'joint_state': np.zeros(7),
                    'timestamp': time.time()
                }

            # 将夹爪位置从 0-255 映射到 0-MAX_GRIPPER_ANGLE_RAD
            # 0 (全开) -> 0 弧度, 255 (全关) -> MAX_GRIPPER_ANGLE_RAD 弧度
            gripper_angle_rad = (gripper_position_raw / 255.0) * self.MAX_GRIPPER_ANGLE_RAD

            # 组合关节角度和夹爪角度
            # joint_positions 是一个元组，需要转换为列表再扩展
            full_joint_state = list(joint_positions) + [gripper_angle_rad]
            
            timestamp = time.time()
            
            self.logger.debug(f"读取状态 - 关节: {full_joint_state[:6]}, 夹爪: {full_joint_state[6]:.4f}")

            return {
                'joint_state': np.array(full_joint_state), # 确保是numpy数组
                'timestamp': timestamp
            }
        except Exception as e:
            self.logger.error(f"读取UR5/夹爪状态时出错: {e}")
            return {
                'joint_state': np.zeros(7),
                'timestamp': time.time()
            }

