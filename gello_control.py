# gello_control.py
import time
import logging
import numpy as np
from typing import Optional, Dict, Any

try:
    from gello.agents.gello_agent import GelloAgent
except ImportError:
    GelloAgent = None
    logging.critical("Gello库未安装或找不到。请确保已正确安装gello。")

class GelloController:
    """
    封装Gello Agent，提供一个简洁的接口用于遥操作。
    """
    def __init__(self, port: str, start_joints: Optional[np.ndarray] = None):
        """
        初始化Gello控制器。

        Args:
            port (str): Gello设备的串口路径 (例如, "/dev/ttyUSB0")。
            start_joints (Optional[np.ndarray]): 机器人的初始关节角度（弧度）。
                                                Gello将以此作为参考零点。
        """
        self.logger = logging.getLogger("GelloController")
        if GelloAgent is None:
            raise ImportError("Gello库不可用，无法创建GelloController。")

        self.port = port
        self.start_joints = start_joints
        self.agent: Optional[GelloAgent] = None
        self.is_connected = False
        
        self.logger.info(f"初始化Gello控制器，端口: {self.port}")

    def connect(self) -> bool:
        """连接到Gello设备并初始化Agent。"""
        if self.is_connected:
            return True
        self.logger.info("正在连接到Gello设备...")
        try:
            # 关键：GelloAgent需要知道机器人的起始关节位置
            self.agent = GelloAgent(port=self.port, start_joints=self.start_joints)
            self.is_connected = True
            self.logger.info("Gello设备连接并初始化成功。")
            return True
        except Exception as e:
            self.logger.error(f"连接Gello设备时出错: {e}", exc_info=True)
            return False

    def get_action(self, observation: Dict[str, Any]) -> Optional[np.ndarray]:
        """
        根据当前的机器人观测值，获取Gello的目标动作。

        Args:
            observation (Dict[str, Any]): 机器人当前的观测数据，
                                          必须包含 'joint_state' 键。

        Returns:
            Optional[np.ndarray]: 目标关节角度 (包含夹爪)。如果未连接，返回None。
        """
        if not self.is_connected or self.agent is None:
            self.logger.warning("Gello未连接，无法获取动作。")
            return None
        
        # GelloAgent的act方法需要一个包含 'joint_positions' 的字典
        # 我们的 ur_control.read_joint_state() 返回的格式是 {'joint_state': ...}
        # 所以我们需要做一个简单的转换
        gello_obs = {'joint_positions': observation.get('joint_state')}
        if gello_obs['joint_positions'] is None:
            self.logger.error("传入的观测数据中缺少 'joint_state'。")
            return None

        return self.agent.act(gello_obs)

    def disconnect(self):
        """断开连接 (GelloAgent没有显式的断开方法，主要是为了接口一致性)"""
        self.logger.info("Gello控制器断开连接。")
        self.is_connected = False
        self.agent = None