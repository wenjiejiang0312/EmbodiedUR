#!/usr/bin/env python3
# coding=utf-8

"""
进程管理器模块，负责多进程架构下的进程创建、通信和数据同步
"""

import os
import sys
import time
import logging
import multiprocessing as mp
from multiprocessing import Process, Queue, Event, Manager
from multiprocessing.managers import DictProxy  # <-- 修复：导入正确的类型
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
from queue import Empty
import csv
import json  # Ensure json is imported for config handling
from pathlib import Path  # For path manipulation

# 导入UR5和Robotiq夹爪相关的库（全局导入，为了 ArmController 类定义）
# 确保 rtde_python_package 和 robotiq_gripper 已安装
try:
    from rtde_receive import RTDEReceiveInterface
    from robotiq_gripper import RobotiqGripper
except ImportError:
    # 仅在 ArmController 或 DataCollector 使用时才需要，但为了避免在 worker 导入时多次检查，放在这里。
    # 实际项目中，通常在主程序入口检查所有依赖。
    pass  # Let the ArmController constructor handle the specific ImportError

# 导入 OpenCV
try:
    import cv2
except ImportError:
    logging.warning("OpenCV (cv2) 未安装。图像捕获和显示功能将不可用。")
    cv2 = None

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])


# ==============================================================================
# 已有代码（ArmController，Camera，_load_camera_config） - 保持不变或微调
# ==============================================================================

# --- ArmController 类 (来自您之前的代码，粘贴在这里确保完整性) ---
class ArmController:
    """
    机械臂控制类，用于简化与UR5机械臂和Robotiq夹爪的交互
    主要功能：连接/断开连接、读取关节角度
    """
    MAX_GRIPPER_ANGLE_RAD = 0.8  # 例如，约为 45 度 (0.8 radians)

    def __init__(self, ur_gripper_config_path: str = "ur_gripper_config.json", debug_mode: bool = False):
        self.logger = logging.getLogger("ArmController")
        if debug_mode:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.INFO)

        self.logger.info(f"初始化UR5机械臂和Robotiq夹爪控制器，从配置文件 '{ur_gripper_config_path}' 读取配置。")

        self.ur5_ip: Optional[str] = None
        self.gripper_ip: Optional[str] = None
        self.gripper_port: Optional[int] = None

        if not self._load_ur_gripper_config(ur_gripper_config_path):
            raise ValueError(f"无法从配置文件 '{ur_gripper_config_path}' 加载UR5和夹爪的配置。请检查配置文件路径和内容。")

        self.rtde_receive: Optional[RTDEReceiveInterface] = None
        self.gripper: Optional[RobotiqGripper] = None
        self.is_connected = False

    def _load_ur_gripper_config(self, config_path: str) -> bool:
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                robot_config = json.load(f)

            if not isinstance(robot_config, dict):
                self.logger.error(f"配置文件 '{config_path}' 格式不正确，预期为字典。")
                return False

            self.ur5_ip = robot_config.get("ur5_ip")
            self.gripper_ip = robot_config.get("gripper_ip")
            self.gripper_port = robot_config.get("gripper_port")

            if not all([self.ur5_ip, self.gripper_ip, self.gripper_port is not None]):
                self.logger.error(f"配置文件 '{config_path}' 缺少必要的IP/端口信息 (ur5_ip, gripper_ip, gripper_port)。")
                return False

            self.logger.info(
                f"成功加载UR5和夹爪配置: UR5 IP={self.ur5_ip}, Gripper IP={self.gripper_ip}, Port={self.gripper_port}")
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
        if self.is_connected:
            self.logger.info("机械臂和夹爪已连接，无需重复连接。")
            return True

        if not all([self.ur5_ip, self.gripper_ip, self.gripper_port is not None]):
            self.logger.error("UR5或夹爪IP/端口未从配置文件中加载，无法连接。请检查初始化参数和配置文件。")
            self.is_connected = False
            return False

        self.logger.info(f"正在连接UR5机械臂 ({self.ur5_ip})...")
        try:
            # Import RTDEReceiveInterface here to ensure it's loaded within the process
            from rtde_receive import RTDEReceiveInterface
            self.rtde_receive = RTDEReceiveInterface(self.ur5_ip)
            time.sleep(0.5)
            if not self.rtde_receive.isConnected():
                self.logger.error("UR5 RTDE连接失败。")
                self.is_connected = False
                if self.rtde_receive: self.rtde_receive.disconnect()
                return False
            self.logger.info("UR5 RTDE连接成功。")

            self.logger.info(f"正在连接Robotiq夹爪 ({self.gripper_ip}:{self.gripper_port})...")
            # Import RobotiqGripper here
            from robotiq_gripper import RobotiqGripper
            self.gripper = RobotiqGripper()
            self.gripper.connect(hostname=self.gripper_ip, port=self.gripper_port)
            self.gripper.activate()
            time.sleep(1)

            self.logger.info("Robotiq夹爪连接并激活完成。")
            self.is_connected = True
        except Exception as e:
            self.logger.error(f"连接UR5机械臂或Robotiq夹爪时出错: {e}")
            self.is_connected = False
            self.disconnect()  # Clean up any partial connections

        return self.is_connected

    def disconnect(self) -> None:
        if not self.is_connected:
            self.logger.info("机械臂和夹爪已经断开连接，无需重复操作。")
            return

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
            self.rtde_receive = None
            self.gripper = None

    def read_joint_state(self) -> Dict[str, Any]:
        if not self.is_connected:
            self.logger.warning("机械臂或夹爪未连接，无法读取状态。返回空数据。")
            return {
                'joint_state': np.zeros(7, dtype=float),
                'timestamp': time.time()
            }

        try:
            joint_positions = self.rtde_receive.getActualQ()
            if joint_positions is None:
                self.logger.warning("未能获取UR5关节位置，可能连接中断或数据为空。")
                return {
                    'joint_state': np.zeros(7, dtype=float),
                    'timestamp': time.time()
                }

            gripper_position_raw = self.gripper.get_current_position()
            if gripper_position_raw is None:
                self.logger.warning("未能获取Robotiq夹爪位置，可能连接中断或数据为空。")
                return {
                    'joint_state': np.zeros(7, dtype=float),
                    'timestamp': time.time()
                }

            gripper_angle_rad = (gripper_position_raw / 255.0) * self.MAX_GRIPPER_ANGLE_RAD
            full_joint_state = list(joint_positions) + [gripper_angle_rad]

            timestamp = time.time()
            self.logger.debug(f"读取状态 - 关节: {full_joint_state[:6]}, 夹爪: {full_joint_state[6]:.4f}")

            return {
                'joint_state': np.array(full_joint_state, dtype=float),
                'timestamp': timestamp
            }
        except Exception as e:
            self.logger.error(f"读取UR5/夹爪状态时出错: {e}")
            return {
                'joint_state': np.zeros(7, dtype=float),
                'timestamp': time.time()
            }


# --- Camera 类 (来自您之前的代码，粘贴在这里确保完整性) ---
class Camera:
    """单个摄像头类，负责与摄像头设备通信和捕获图像"""

    def __init__(self, camera_id: Union[int, str], name: str, width: int = 640, height: int = 480, fps: int = 30):
        self.logger = logging.getLogger(f"Camera[{name}]")
        self.camera_id = camera_id
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.is_connected = False
        self.current_frame = None
        self.frame_count = 0
        self.last_frame_time = 0
        self.logger.info(f"初始化摄像头: ID={camera_id}, 名称={name}, 分辨率={width}x{height}, FPS={fps}")

    def connect(self) -> bool:
        if self.is_connected:
            self.logger.warning("摄像头已连接，忽略请求")
            return True
        try:
            # Import cv2 here to ensure it's loaded within the process
            import cv2
            self.logger.info(f"正在连接摄像头: {self.camera_id}")
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                self.logger.error(f"无法连接到摄像头: {self.camera_id}")
                return False

            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)

            ret, frame = self.cap.read()
            if not ret or frame is None:
                self.logger.error("无法从摄像头读取图像")
                self.cap.release()
                return False
            self.is_connected = True
            self.current_frame = frame
            self.frame_count = 1
            self.last_frame_time = time.time()
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.logger.info(f"摄像头连接成功，实际分辨率: {actual_width}x{actual_height}, 实际帧率: {actual_fps}")
            if (actual_width != self.width and self.width != 0) or \
                    (actual_height != self.height and self.height != 0):
                self.logger.warning(
                    f"实际分辨率与请求不符: 请求={self.width}x{self.height}, 实际={actual_width}x{actual_height}")
                self.width = actual_width
                self.height = actual_height
            if actual_fps > 0 and abs(actual_fps - self.fps) > 0.1 and self.fps != 0:
                self.logger.warning(f"实际帧率与请求不符: 请求={self.fps}, 实际={actual_fps}")
                self.fps = actual_fps
            return True
        except Exception as e:
            self.logger.error(f"连接摄像头时出错: {e}")
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.is_connected = False
            return False

    def disconnect(self) -> None:
        if not self.is_connected:
            self.logger.info("摄像头已断开，无需重复操作。")
            return
        self.logger.info(f"正在断开摄像头 {self.name} 连接")
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_connected = False

    def capture_frame(self) -> Tuple[Optional[np.ndarray], float]:
        if not self.is_connected or self.cap is None:
            self.logger.warning("摄像头未连接，无法捕获图像。")
            return None, 0.0
        try:
            import cv2  # Ensure cv2 is available
            ret, frame = self.cap.read()
            timestamp = time.time()
            if not ret or frame is None:
                self.logger.warning(f"读取图像失败 for camera {self.name}.")
                self.disconnect()
                return None, 0.0
            self.current_frame = frame
            self.frame_count += 1
            self.last_frame_time = timestamp
            return frame, timestamp
        except Exception as e:
            self.logger.error(f"捕获图像时出错 for camera {self.name}: {e}")
            self.disconnect()
            return None, 0.0

    def get_resolution(self) -> Tuple[int, int]:
        return (self.width, self.height)

    def set_resolution(self, width: int, height: int) -> bool:
        if not self.is_connected or self.cap is None:
            self.logger.warning("摄像头未连接，无法设置分辨率")
            return False
        try:
            import cv2  # Ensure cv2 is available
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if actual_width != width or actual_height != height:
                self.logger.warning(f"设置分辨率失败: 请求={width}x{height}, 实际={actual_width}x{actual_height}")
                return False
            self.width = actual_width
            self.height = actual_height
            self.logger.info(f"分辨率已设置为: {self.width}x{self.height}")
            return True
        except Exception as e:
            self.logger.error(f"设置分辨率时出错: {e}")
            return False


# --- JSON 配置加载函数 (来自您之前的代码，作为辅助函数) ---
def _load_camera_config(config_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
    """
    从 JSON 文件加载摄像头配置
    """
    config_path = Path(config_path)
    if not config_path.exists():
        logging.error(f"配置文件 '{config_path}' 不存在。")
        return None
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
            if not isinstance(config_data, list):
                logging.error("配置文件格式错误：根元素必须是列表。")
                return None
            for i, cam_config in enumerate(config_data):
                if not isinstance(cam_config, dict):
                    logging.error(f"配置文件中第 {i + 1} 个摄像头配置不是字典格式。")
                    return None
                # Renamed "id" to "camera_id" for consistency with Camera class constructor
                required_keys = ["name", "camera_id", "width", "height", "fps"]
                if not all(key in cam_config for key in required_keys):
                    logging.error(
                        f"配置文件中第 {i + 1} 个摄像头配置缺少必要字段。所需字段: {required_keys}, 当前: {cam_config.keys()}")
                    return None
            return config_data
    except json.JSONDecodeError as e:
        logging.error(f"解析配置文件 '{config_path}' 时出错: {e}")
        return None
    except Exception as e:
        logging.error(f"加载配置文件 '{config_path}' 时发生未知错误: {e}")
        return None


# ==============================================================================
# 修改后的 ProcessManager
# ==============================================================================

class DataPacket:
    """用于进程间传递的数据包"""

    def __init__(self, data_type: str, timestamp: float, data: Any):
        self.data_type = data_type  # 'arm' 或 摄像头名称
        self.timestamp = timestamp  # 数据时间戳
        self.data = data  # 数据内容


class ProcessManager:
    """进程管理器，负责创建和管理各个子进程"""

    def __init__(self, main_config_path: str = "process_manager_config.json", mode: str = "eval"):
        """
        初始化进程管理器

        参数:
            main_config_path: 主配置文件路径，包含机器人和摄像头子配置文件的路径。
            mode: 运行模式 ("eval" 或 "record")
        """
        self.logger = logging.getLogger("ProcessManager")
        self.main_config_path = main_config_path
        self.mode = mode

        self.main_config: Dict[str, Any] = {}
        self.ur_gripper_config_file: Optional[str] = None
        self.camera_config_file: Optional[str] = None
        self.debug_mode: bool = False
        self.camera_configs: List[Dict[str, Any]] = []  # 存储解析后的摄像头配置列表
        self.arm_name: str = "UR5_Gripper"  # 默认机械臂名称，可从配置文件获取

        # 尝试加载主配置文件
        if not self._load_main_config():
            raise ValueError(f"无法加载主配置文件 '{main_config_path}' 或其引用的子配置。")

        self.processes = {}

        # 进程通信队列
        self.arm_queue = Queue(maxsize=10)  # 机械臂数据队列
        self.camera_queues = {cam['name']: Queue(maxsize=90) for cam in self.camera_configs}  # 每个摄像头一个队列
        self.sync_queue = Queue(maxsize=5)  # 同步进程到显示/保存进程的队列

        # 数据路由队列/共享状态
        self.display_queue = Queue(maxsize=5)  # 主进程获取同步数据用的队列 (eval模式)
        self.save_queue = Queue()  # 数据保存进程用的队列 (record模式)

        # 进程控制事件
        self.stop_event = Event()

        # 共享管理器
        self.manager = Manager()
        self.shared_state = self.manager.dict()
        self.shared_state['running'] = False
        self.shared_state['sync_data'] = None  # 用于record模式下主进程直接获取最新同步数据
        self.shared_state['save_mode'] = False
        self.shared_state['save_path'] = None

    def _load_main_config(self) -> bool:
        """从主配置文件加载子配置文件路径及其他全局配置。"""
        try:
            with open(self.main_config_path, 'r', encoding='utf-8') as f:
                self.main_config = json.load(f)

            if not isinstance(self.main_config, dict):
                self.logger.error(f"主配置文件 '{self.main_config_path}' 格式不正确，预期为字典。")
                return False

            self.ur_gripper_config_file = self.main_config.get("ur_gripper_config_file")
            self.camera_config_file = self.main_config.get("camera_config_file")
            self.debug_mode = self.main_config.get("debug_mode", False)
            self.arm_name = self.main_config.get("arm_name", "UR5_Gripper")  # 允许在主配置中定义机械臂名称

            if not all([self.ur_gripper_config_file, self.camera_config_file]):
                self.logger.error(
                    f"主配置文件 '{self.main_config_path}' 缺少必要的子配置路径 (ur_gripper_config_file, camera_config_file)。")
                return False

            self.logger.info(
                f"主配置加载成功: 机器人配置='{self.ur_gripper_config_file}', 摄像头配置='{self.camera_config_file}'")

            # 加载摄像头详细配置
            self.camera_configs = _load_camera_config(self.camera_config_file)
            if self.camera_configs is None:
                self.logger.error(f"无法从配置文件 '{self.camera_config_file}' 加载摄像头配置。")
                return False

            return True

        except FileNotFoundError:
            self.logger.error(f"主配置文件未找到: {self.main_config_path}")
            return False
        except json.JSONDecodeError as e:
            self.logger.error(f"解析主配置文件 '{self.main_config_path}' 失败，请检查JSON格式: {e}")
            return False
        except Exception as e:
            self.logger.error(f"加载主配置时发生未知错误: {e}")
            return False

    def start_processes(self) -> bool:
        """
        启动所有子进程

        返回:
            启动是否成功
        """
        try:
            self.logger.info("正在启动所有进程...")
            self.shared_state['running'] = True

            # 1. 启动机械臂数据采集进程
            arm_process = Process(
                target=self._arm_process_worker,
                args=(self.ur_gripper_config_file, self.debug_mode, self.arm_queue, self.stop_event)
            )
            arm_process.daemon = True
            arm_process.start()
            self.processes['arm'] = arm_process

            # 2. 启动摄像头数据采集进程
            for cam_config in self.camera_configs:
                camera_name = cam_config['name']
                # 队列已在 __init__ 中为每个摄像头创建
                camera_queue = self.camera_queues[camera_name]

                camera_process = Process(
                    target=self._camera_process_worker,
                    args=(cam_config, self.debug_mode, camera_queue, self.stop_event)
                )
                camera_process.daemon = True
                camera_process.start()
                self.processes[f'camera_{camera_name}'] = camera_process

            # 3. 启动数据同步进程
            sync_process = Process(
                target=self._sync_process_worker,
                args=(self.arm_queue, self.camera_queues, self.sync_queue, self.stop_event)
            )
            sync_process.daemon = True
            sync_process.start()
            self.processes['sync'] = sync_process

            # 4. 数据显示/路由进程
            display_process = Process(
                target=self._data_router_process_worker,  # Renamed for clarity
                args=(
                self.mode, self.sync_queue, self.display_queue, self.save_queue, self.stop_event, self.shared_state)
            )
            display_process.daemon = True
            display_process.start()
            self.processes['data_router'] = display_process

            # 5. 保存数据进程 (仅在 record 模式下启用，但可以始终启动，根据 save_mode 控制行为)
            # 确保传递 arm_name 和 camera_names 以便 worker 可以创建正确的路径和 CSV 头部
            save_process = Process(
                target=self._data_record_process_worker,
                args=(
                self.save_queue, self.stop_event, self.arm_name, list(self.camera_queues.keys()), self.shared_state)
            )
            save_process.daemon = True
            save_process.start()
            self.processes['data_recorder'] = save_process  # Use a more descriptive name for tracking

            self.logger.info(f"所有进程已启动: {len(self.processes)}个进程")
            return True

        except Exception as e:
            self.logger.exception(f"启动进程时发生异常: {e}")
            self.stop_processes()
            return False

    def stop_processes(self) -> None:
        """停止所有子进程"""
        self.logger.info("正在停止所有进程...")
        self.shared_state['running'] = False
        self.stop_event.set()

        # 等待所有进程结束
        for name, process in self.processes.items():
            if process.is_alive():
                self.logger.info(f"等待进程结束: {name}")
                process.join(timeout=5.0)  # 增加等待时间

                if process.is_alive():
                    self.logger.warning(f"进程未响应，强制终止: {name}")
                    process.terminate()

        # 清空所有队列
        self._clear_queue(self.arm_queue)
        for queue in self.camera_queues.values():
            self._clear_queue(queue)
        self._clear_queue(self.sync_queue)
        self._clear_queue(self.display_queue)
        self._clear_queue(self.save_queue)  # 确保清空保存队列

        self.processes.clear()
        self.manager.shutdown()  # 关闭共享管理器
        self.logger.info("所有进程已停止")

    def get_synchronized_data(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        """
        从同步队列获取一帧同步后的数据（主要用于 eval 模式）

        参数:
            timeout: 超时时间(秒)

        返回:
            同步后的数据，如果超时则返回None
        """
        if not self.shared_state['running']:
            self.logger.warning("进程管理器未运行，无法获取数据")
            return None

        try:
            if self.mode == "eval":
                data = self.display_queue.get(timeout=timeout)
                return data
            elif self.mode == "record":
                # 在 record 模式下，主进程直接从共享状态获取数据
                # 注意：这可能不是最新帧，且需要自行清空
                data = self.shared_state.get('sync_data')
                # 可以在此处选择性地清空 shared_state['sync_data']，例如:
                # self.shared_state['sync_data'] = None
                return data
            else:
                self.logger.warning(f"未知模式 '{self.mode}'，无法获取数据。")
                return None

        except Empty:
            return None  # 队列为空
        except Exception as e:
            self.logger.error(f"获取同步数据时出错: {e}")
            return None

    def start_save(self, save_path: str) -> None:
        """
        开始数据保存，设置共享状态
        """
        if not self.shared_state['running']:
            self.logger.warning("进程管理器未运行，无法开始保存。")
            return

        save_path_obj = Path(save_path)
        if not save_path_obj.exists():
            try:
                save_path_obj.mkdir(parents=True, exist_ok=True)
                self.logger.info(f"创建保存目录: {save_path_obj}")
            except Exception as e:
                self.logger.error(f"创建保存目录 '{save_path_obj}' 失败: {e}")
                return

        self.shared_state['save_path'] = str(save_path_obj.resolve())  # 存储绝对路径
        self.shared_state['save_mode'] = True
        self.logger.info(f"已设置保存模式为 True，保存路径为: {self.shared_state['save_path']}")

    def stop_save(self) -> None:
        """
        停止数据保存，设置共享状态
        """
        if not self.shared_state['running']:
            self.logger.warning("进程管理器未运行，无法停止保存。")
            return

        self.shared_state['save_mode'] = False
        self.shared_state['save_path'] = None  # 清除保存路径
        self.logger.info("已设置保存模式为 False。")

    def _clear_queue(self, queue: Queue) -> None:
        """清空队列"""
        while True:
            try:
                queue.get_nowait()
            except Empty:
                break
            except Exception as e:
                self.logger.warning(f"清空队列时出错: {e}")
                break

    def _arm_process_worker(self, ur_gripper_config_path: str, debug_mode: bool, output_queue: Queue,
                            stop_event: Event) -> None:
        """机械臂数据采集进程"""
        logger = logging.getLogger("ArmProcess")
        if debug_mode:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)

        logger.info("机械臂数据采集进程已启动")
        arm_controller: Optional[ArmController] = None

        try:
            arm_controller = ArmController(
                ur_gripper_config_path=ur_gripper_config_path,
                debug_mode=debug_mode
            )

            if not arm_controller.connect():
                logger.error("无法连接机械臂，进程终止")
                return

            logger.info("机械臂已连接，开始数据采集")

            while not stop_event.is_set():
                arm_data = arm_controller.read_joint_state()
                timestamp = arm_data.pop('timestamp', time.time())

                packet = DataPacket(
                    data_type='arm',
                    timestamp=timestamp,
                    data=arm_data
                )

                try:
                    output_queue.put(packet, timeout=0.1)  # 使用 timeout 避免永久阻塞
                except Empty:
                    pass
                except Exception as e:
                    logger.debug(f"机械臂队列已满或放入失败: {e}")
                    # 如果队列满，可以尝试丢弃最旧的数据再放入
                    if not output_queue.empty():
                        try:
                            output_queue.get_nowait()
                            output_queue.put(packet, timeout=0.01)  # 再次尝试，给一个更短的timeout
                        except Exception as e_inner:
                            logger.debug(f"尝试丢弃旧数据后仍无法放入机械臂队列: {e_inner}")

                # 控制采集频率，例如每秒100次 (10ms间隔)
                time.sleep(0.01)

        except Exception as e:
            logger.exception(f"机械臂数据采集进程异常: {e}")
        finally:
            if arm_controller and arm_controller.is_connected:
                arm_controller.disconnect()
            logger.info("机械臂数据采集进程已结束")

    def _camera_process_worker(self, camera_config_dict: Dict[str, Any], debug_mode: bool, output_queue: Queue,
                               stop_event: Event) -> None:
        """摄像头数据采集进程"""
        logger = logging.getLogger(f"CameraProcess[{camera_config_dict['name']}]")
        if debug_mode:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)

        camera_name = camera_config_dict["name"]
        logger.info(f"摄像头[{camera_name}]数据采集进程已启动")

        camera: Optional[Camera] = None

        try:
            camera = Camera(
                camera_id=camera_config_dict["camera_id"],
                name=camera_config_dict["name"],
                width=camera_config_dict["width"],
                height=camera_config_dict["height"],
                fps=camera_config_dict["fps"]
            )

            if not camera.connect():
                logger.error(f"无法连接摄像头[{camera_name}]，进程终止")
                return

            logger.info(f"摄像头[{camera_name}]已连接，开始数据采集")

            # 跟踪帧率性能
            frame_count = 0
            last_fps_check = time.time()

            while not stop_event.is_set():
                frame, timestamp = camera.capture_frame()

                if frame is None:
                    # 如果捕获失败，Camera类内部应该已经记录了错误和断开连接
                    logger.warning(f"摄像头[{camera_name}]捕获图像失败，跳过此帧。")
                    if not camera.is_connected:
                        logger.error(f"摄像头[{camera_name}]连接已断开，尝试重新连接...")
                        if not camera.connect():  # 尝试重新连接
                            logger.error(f"无法重新连接摄像头[{camera_name}]，进程终止。")
                            break  # 终止进程
                    time.sleep(0.05)  # 暂停一下，避免高速失败循环
                    continue

                packet = DataPacket(
                    data_type=camera_name,
                    timestamp=timestamp,
                    data=frame
                )

                try:
                    # 如果队列满了，直接丢弃当前帧，保证只有最新的帧会被处理
                    if output_queue.full():
                        try:
                            output_queue.get_nowait()  # 丢弃最旧的
                            output_queue.put(packet, block=False)  # 尝试放入新的
                        except Exception as e:
                            logger.debug(f"摄像头[{camera_name}]队列已满，且无法替换旧帧: {e}")
                    else:
                        output_queue.put(packet, block=False)

                    frame_count += 1
                    now = time.time()
                    if now - last_fps_check >= 5.0:
                        fps = frame_count / (now - last_fps_check)
                        logger.debug(f"摄像头[{camera_name}]实时帧率: {fps:.1f}fps")
                        frame_count = 0
                        last_fps_check = now

                except Exception as e:
                    logger.debug(f"摄像头[{camera_name}]数据放入队列失败: {e}")
                    pass  # 如果无法放入队列，直接跳过

        except Exception as e:
            logger.exception(f"摄像头[{camera_name}]数据采集进程异常: {e}")
        finally:
            if camera and camera.is_connected:
                camera.disconnect()
            logger.info(f"摄像头[{camera_name}]数据采集进程已结束")

    def _sync_process_worker(self, arm_queue: Queue, camera_queues: Dict[str, Queue],
                             output_queue: Queue, stop_event: Event) -> None:
        """数据同步进程"""
        logger = logging.getLogger("SyncProcess")
        logger.info("数据同步进程已启动")

        arm_buffer: List[DataPacket] = []
        camera_buffers: Dict[str, List[DataPacket]] = {name: [] for name in camera_queues.keys()}

        ARM_BUFFER_SIZE = 30
        CAMERA_BUFFER_SIZE = 60  # 允许更多缓存以增加同步成功率
        CAM_MAX_TIME_DIFF = 0.050  # 50ms
        ARM_MAX_TIME_DIFF = 0.020  # 20ms

        try:
            while not stop_event.is_set():
                # 1. 从所有队列读取数据并添加到缓冲区
                while not arm_queue.empty():
                    try:
                        packet = arm_queue.get_nowait()
                        arm_buffer.append(packet)
                    except Empty:
                        break
                    except Exception as e:
                        logger.debug(f"获取机械臂数据时出错: {e}"); break

                for name, queue in camera_queues.items():
                    while not queue.empty():
                        try:
                            packet = queue.get_nowait()
                            camera_buffers[name].append(packet)
                        except Empty:
                            break
                        except Exception as e:
                            logger.debug(f"获取摄像头[{name}]数据时出错: {e}"); break

                # 2. 限制缓冲区大小，保留最新的数据
                if len(arm_buffer) > ARM_BUFFER_SIZE:
                    arm_buffer = arm_buffer[-ARM_BUFFER_SIZE:]

                for name in camera_buffers:
                    if len(camera_buffers[name]) > CAMERA_BUFFER_SIZE:
                        camera_buffers[name] = camera_buffers[name][-CAMERA_BUFFER_SIZE:]

                # 3. 快速检查是否有足够的数据进行同步
                if len(arm_buffer) < 1 or any(len(buf) < 1 for buf in camera_buffers.values()):
                    time.sleep(0.005)  # 短暂等待数据
                    continue

                # 4. 摄像头同步逻辑
                camera_names = list(camera_buffers.keys())
                num_cameras = len(camera_names)

                if num_cameras == 0:
                    logger.warning("没有配置摄像头，无法进行同步")
                    time.sleep(0.01)
                    continue

                synchronized_camera_packets: Dict[str, Tuple[int, DataPacket]] = {}
                avg_camera_timestamp: Optional[float] = None
                max_timestamp_diff_among_cameras = float('inf')

                if num_cameras == 1:
                    cam_name = camera_names[0]
                    if not camera_buffers[cam_name]: continue
                    latest_frame_idx = len(camera_buffers[cam_name]) - 1
                    latest_frame_packet = camera_buffers[cam_name][latest_frame_idx]

                    synchronized_camera_packets[cam_name] = (latest_frame_idx, latest_frame_packet)
                    avg_camera_timestamp = latest_frame_packet.timestamp
                    max_timestamp_diff_among_cameras = 0.0
                else:  # num_cameras >= 2
                    found_sync_set = False
                    ref_cam_name = camera_names[0]
                    ref_cam_buffer = camera_buffers[ref_cam_name]

                    for ref_idx in range(len(ref_cam_buffer) - 1, -1, -1):
                        ref_packet = ref_cam_buffer[ref_idx]
                        t_ref = ref_packet.timestamp

                        current_selection_candidate: Dict[str, Tuple[int, DataPacket]] = {
                            ref_cam_name: (ref_idx, ref_packet)}
                        current_timestamps_in_candidate = [t_ref]
                        all_others_matched = True

                        for i in range(1, num_cameras):
                            other_cam_name = camera_names[i]
                            other_cam_buffer = camera_buffers[other_cam_name]

                            best_match_other_idx = -1
                            min_diff_for_this_other_cam = float('inf')

                            # 寻找最接近的帧，从最新开始往前找
                            for k_idx in range(len(other_cam_buffer) - 1, -1, -1):
                                other_packet_candidate = other_cam_buffer[k_idx]
                                diff = abs(other_packet_candidate.timestamp - t_ref)
                                if diff < min_diff_for_this_other_cam:
                                    min_diff_for_this_other_cam = diff
                                    best_match_other_idx = k_idx
                                if diff < CAM_MAX_TIME_DIFF / 2:
                                    break

                            if best_match_other_idx != -1 and min_diff_for_this_other_cam <= CAM_MAX_TIME_DIFF:
                                current_selection_candidate[other_cam_name] = (
                                best_match_other_idx, other_cam_buffer[best_match_other_idx])
                                current_timestamps_in_candidate.append(other_cam_buffer[best_match_other_idx].timestamp)
                            else:
                                all_others_matched = False
                                break

                        if not all_others_matched:
                            continue

                        if len(current_timestamps_in_candidate) == num_cameras:
                            max_ts = max(current_timestamps_in_candidate)
                            min_ts = min(current_timestamps_in_candidate)
                            current_spread = max_ts - min_ts

                            if current_spread <= CAM_MAX_TIME_DIFF:
                                synchronized_camera_packets = current_selection_candidate
                                avg_camera_timestamp = sum(current_timestamps_in_candidate) / num_cameras
                                max_timestamp_diff_among_cameras = current_spread
                                found_sync_set = True
                                break

                    if not found_sync_set:
                        time.sleep(0.005)  # Wait for more data
                        continue

                if avg_camera_timestamp is None:
                    time.sleep(0.005)
                    continue

                # 6. 找到与平均摄像头时间戳最接近的机械臂数据
                closest_arm_packet = None
                min_arm_diff = float('inf')

                if not arm_buffer:
                    time.sleep(0.005)
                    continue

                # 从最新帧开始向前查找
                for arm_packet_candidate in reversed(arm_buffer):
                    time_diff = abs(arm_packet_candidate.timestamp - avg_camera_timestamp)
                    if time_diff < min_arm_diff:
                        min_arm_diff = time_diff
                        closest_arm_packet = arm_packet_candidate
                    if time_diff < ARM_MAX_TIME_DIFF / 2:
                        break

                if closest_arm_packet is None or min_arm_diff > ARM_MAX_TIME_DIFF:
                    time.sleep(0.005)
                    continue

                # 7. 构建同步数据包
                sync_data = {
                    'timestamp': avg_camera_timestamp,
                    'arm_data': closest_arm_packet.data,
                    'arm_timestamp': closest_arm_packet.timestamp,
                    'images': {},
                    'images_timestamps': {}
                }

                for name, (_, packet) in synchronized_camera_packets.items():
                    sync_data['images'][name] = packet.data
                    sync_data['images_timestamps'][name] = packet.timestamp

                sync_data['time_diff'] = {
                    'arm_to_avg': closest_arm_packet.timestamp - avg_camera_timestamp,
                    'cam_max_spread': max_timestamp_diff_among_cameras
                }

                logger.debug(
                    f"摄像头时间戳最大差值: {max_timestamp_diff_among_cameras * 1000:.2f}ms, 机械臂时间差: {min_arm_diff * 1000:.2f}ms")

                try:
                    output_queue.put(sync_data, block=False)

                    for cam_name, (_, packet) in synchronized_camera_packets.items():
                        camera_buffers[cam_name] = [p for p in camera_buffers[cam_name] if
                                                    p.timestamp > packet.timestamp]

                    arm_buffer = [p for p in arm_buffer if p.timestamp > closest_arm_packet.timestamp]

                except Exception as e:
                    logger.debug(f"同步队列已满或输出时出错，丢弃当前帧: {e}")

        except Exception as e:
            logger.exception(f"数据同步进程异常: {e}")
        finally:
            logger.info("数据同步进程已结束")

    def _data_router_process_worker(self, mode: str, sync_queue: Queue, display_queue: Queue,
                                    save_queue: Queue, stop_event: Event, shared_state: DictProxy) -> None:
        """
        数据路由进程，根据模式将同步数据分发到显示队列或共享状态，并转发到保存队列。
        """
        logger = logging.getLogger("DataRouterProcess")
        logger.info("数据路由进程已启动")

        try:
            while not stop_event.is_set():
                try:
                    sync_data = sync_queue.get(timeout=0.05)  # 短超时确保响应停止信号

                    # 根据 mode 路由数据到主进程可访问的地方
                    if mode == "eval":
                        try:
                            if display_queue.full():
                                display_queue.get_nowait()  # 丢弃旧数据
                            display_queue.put(sync_data, block=False)
                        except Exception as e:
                            logger.debug(f"显示队列操作失败: {e}")
                    elif mode == "record":
                        shared_state['sync_data'] = sync_data  # 写入共享状态
                    else:
                        logger.warning(f"未知模式 '{mode}'，无法路由数据。")
                        continue

                    # 检查是否需要保存数据
                    if shared_state.get('save_mode', False):
                        try:
                            save_queue.put(sync_data, block=False)
                        except Exception as e:
                            logger.debug(f"保存队列已满，丢弃待保存数据: {e}")

                except Empty:
                    continue
                except Exception as e:
                    logger.error(f"处理同步数据时出错: {e}", exc_info=True)

        except Exception as e:
            logger.exception(f"数据路由进程异常: {e}")
        finally:
            logger.info("数据路由进程已结束")

    def _data_record_process_worker(self, save_queue: Queue, stop_event: Event,
                                    arm_name: str, camera_names: List[str], shared_state: DictProxy) -> None:
        """数据保存进程，用于将数据写入磁盘"""
        logger = logging.getLogger("RecordProcess")
        logger.info("数据保存进程已启动")

        # 确保 cv2 在此进程中可用
        try:
            import cv2
        except ImportError:
            logger.critical("OpenCV (cv2) not found. Data record process cannot save images.")
            return

        image_counters: Dict[str, int] = {name: 0 for name in camera_names}
        arm_counter = 0
        current_active_save_path: Optional[str] = None

        try:
            while not stop_event.is_set():
                current_save_mode = shared_state.get('save_mode', False)
                temp_save_path = shared_state.get('save_path')

                if not current_save_mode or not temp_save_path:
                    if arm_counter > 0 or any(count > 0 for count in image_counters.values()):
                        logger.info("保存模式关闭或路径未设置。重置计数器。")
                        image_counters = {name: 0 for name in camera_names}
                        arm_counter = 0
                        current_active_save_path = None
                    time.sleep(0.1)
                    continue

                if current_active_save_path is None or current_active_save_path != temp_save_path:
                    current_active_save_path = temp_save_path
                    image_counters = {name: 0 for name in camera_names}
                    arm_counter = 0
                    logger.info(f"保存路径已更新或首次设置到: {current_active_save_path}")

                try:
                    data = save_queue.get(timeout=0.1)
                    timestamp = data.get('timestamp', time.time())

                    # 1. 保存摄像头图像
                    for camera_name_in_data, image in data.get('images', {}).items():
                        if camera_name_in_data not in camera_names:
                            logger.warning(f"接收到未知摄像头 '{camera_name_in_data}' 的图像数据，跳过。")
                            continue

                        image_counters[camera_name_in_data] += 1
                        img_filename = f"{image_counters[camera_name_in_data]:05d}.jpg"
                        camera_dir = Path(current_active_save_path) / "camera" / camera_name_in_data
                        img_path = camera_dir / img_filename

                        camera_dir.mkdir(parents=True, exist_ok=True)

                        if isinstance(image, np.ndarray):
                            try:
                                cv2.imwrite(str(img_path), image)
                            except Exception as e:
                                logger.error(f"保存图像 '{img_path}' 失败: {e}")
                        else:
                            logger.warning(f"摄像头 '{camera_name_in_data}' 图像数据类型错误，跳过保存。")

                    # 2. 保存机械臂关节数据
                    if 'arm_data' in data and 'joint_state' in data['arm_data']:
                        joint_state = data['arm_data']['joint_state']
                        if isinstance(joint_state, np.ndarray):
                            joint_state = joint_state.tolist()

                        arm_dir = Path(current_active_save_path) / arm_name
                        arm_dir.mkdir(parents=True, exist_ok=True)

                        arm_file = arm_dir / "joint_data.csv"
                        is_new_file = not arm_file.exists()

                        with open(arm_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            if is_new_file:
                                header = ["frame_id", "timestamp"] + [f"joint{i + 1}" for i in range(len(joint_state))]
                                writer.writerow(header)
                            row = [arm_counter, timestamp] + list(joint_state)
                            writer.writerow(row)
                            arm_counter += 1

                    if arm_counter > 0 and arm_counter % 50 == 0:
                        logger.info(f"已保存 {arm_counter} 帧数据到 {current_active_save_path}")

                except Empty:
                    continue
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as e:
                    logger.error(f"处理保存数据时出错 (主循环): {e}", exc_info=True)
                    time.sleep(0.1)

            # 停止事件后，清空队列
            logger.info("停止事件已触发，正在清空保存队列中的剩余数据...")
            final_save_path = shared_state.get('save_path', current_active_save_path)

            if not final_save_path:
                logger.warning("最终保存路径未设置，无法保存队列中的剩余数据。")
            else:
                items_processed_in_drain = 0
                while True:
                    try:
                        data = save_queue.get(timeout=0.05)
                        timestamp = data.get('timestamp', time.time())

                        for camera_name_in_data, image in data.get('images', {}).items():
                            if camera_name_in_data not in camera_names: continue
                            image_counters[camera_name_in_data] += 1
                            img_filename = f"{image_counters[camera_name_in_data]:05d}.jpg"
                            camera_dir = Path(final_save_path) / "camera" / camera_name_in_data
                            img_path = camera_dir / img_filename
                            camera_dir.mkdir(parents=True, exist_ok=True)
                            if isinstance(image, np.ndarray):
                                try:
                                    cv2.imwrite(str(img_path), image)
                                except Exception as e:
                                    logger.error(f"清空时保存图像 '{img_path}' 失败: {e}")

                        if 'arm_data' in data and 'joint_state' in data['arm_data']:
                            joint_state = data['arm_data']['joint_state']
                            if isinstance(joint_state, np.ndarray): joint_state = joint_state.tolist()
                            arm_dir = Path(final_save_path) / arm_name
                            arm_dir.mkdir(parents=True, exist_ok=True)
                            arm_file = arm_dir / "joint_data.csv"
                            is_new_file = not arm_file.exists()
                            with open(arm_file, 'a', newline='') as f:
                                writer = csv.writer(f)
                                if is_new_file:
                                    header = ["frame_id", "timestamp"] + [f"joint{i + 1}" for i in
                                                                          range(len(joint_state))]
                                    writer.writerow(header)
                                row = [arm_counter, timestamp] + list(joint_state)
                                writer.writerow(row)
                                arm_counter += 1

                        items_processed_in_drain += 1
                    except Empty:
                        logger.info(f"保存队列已清空。在停止后共处理了 {items_processed_in_drain} 帧额外数据。")
                        break
                    except Exception as e:
                        logger.error(f"清空保存队列时处理数据出错: {e}", exc_info=True)
                        break

        except (KeyboardInterrupt, SystemExit):
            logger.info("数据保存进程被中断或要求退出。")
        except Exception as e:
            logger.exception(f"数据保存进程发生未捕获的严重异常: {e}")
        finally:
            logger.info(f"数据保存进程已结束。最终机械臂数据计数: {arm_counter}。")


# ==============================================================================
# 使用示例
# ==============================================================================

if __name__ == "__main__":
    # --- 0. 创建配置文件 (如果不存在) ---
    MAIN_CONFIG_FILE_PATH = "process_manager_config.json"
    UR_GRIPPER_CONFIG_FILE_PATH = "ur_gripper_config.json"
    CAMERA_CONFIG_FILE_PATH = "camera_config.json"

    if not os.path.exists(UR_GRIPPER_CONFIG_FILE_PATH):
        print(f"配置文件 '{UR_GRIPPER_CONFIG_FILE_PATH}' 不存在，正在自动创建默认配置...")
        default_ur_gripper_config_content = {
            "ur5_ip": "192.168.1.198",
            "gripper_ip": "192.168.1.198",
            "gripper_port": 63352
        }
        with open(UR_GRIPPER_CONFIG_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(default_ur_gripper_config_content, f, indent=4)
        print(f"已创建默认配置文件 '{UR_GRIPPER_CONFIG_FILE_PATH}'。")

    if not os.path.exists(CAMERA_CONFIG_FILE_PATH):
        print(f"配置文件 '{CAMERA_CONFIG_FILE_PATH}' 不存在，正在自动创建默认配置...")
        default_camera_config_content = [
            {
                "name": "camera_front",
                "camera_id": 0,
                "width": 640,
                "height": 480,
                "fps": 30
            }
        ]
        with open(CAMERA_CONFIG_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(default_camera_config_content, f, indent=4)
        print(f"已创建默认配置文件 '{CAMERA_CONFIG_FILE_PATH}'。")

    if not os.path.exists(MAIN_CONFIG_FILE_PATH):
        print(f"主配置文件 '{MAIN_CONFIG_FILE_PATH}' 不存在，正在自动创建默认配置...")
        default_main_config_content = {
            "ur_gripper_config_file": UR_GRIPPER_CONFIG_FILE_PATH,
            "camera_config_file": CAMERA_CONFIG_FILE_PATH,
            "arm_name": "MyUR5",
            "debug_mode": True
        }
        with open(MAIN_CONFIG_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(default_main_config_content, f, indent=4)
        print(f"已创建默认主配置文件 '{MAIN_CONFIG_FILE_PATH}'。\n")
        print("请检查并修改上述配置文件中的IP地址和摄像头ID，然后重新运行脚本。")
        sys.exit(0)

    # --- 1. 实例化 ProcessManager ---
    manager: Optional[ProcessManager] = None
    try:
        run_mode = "record"
        manager = ProcessManager(main_config_path=MAIN_CONFIG_FILE_PATH, mode=run_mode)
    except ValueError as e:
        logging.critical(f"进程管理器初始化失败: {e}")
        sys.exit(1)

    try:
        # --- 2. 启动所有子进程 ---
        if manager.start_processes():
            logging.info(f"\n所有进程已成功启动，运行模式为: {run_mode}。开始数据采集...")

            # --- 3. 根据模式进行数据交互 ---
            if run_mode == "eval":
                logging.info("\n运行在 'eval' 模式。将持续从显示队列获取数据并打印。")
                for i in range(20):
                    sync_data = manager.get_synchronized_data(timeout=5.0)
                    if sync_data:
                        logging.info(f"第 {i + 1} 帧同步数据获取成功:")
                        logging.info(f"  主时间戳: {sync_data['timestamp']:.3f}")
                        logging.info(f"  机械臂关节: {sync_data['arm_data']['joint_state'][:2].tolist()}...")
                        logging.info(f"  图像键: {list(sync_data['images'].keys())}")
                        logging.info(
                            f"  时间差 (ms): 臂:{sync_data['time_diff']['arm_to_avg'] * 1000:.2f}, 摄像头最大扩散:{sync_data['time_diff']['cam_max_spread'] * 1000:.2f}")

                        if cv2 and manager.camera_configs:
                            first_cam_name = manager.camera_configs[0]['name']
                            image_to_show = sync_data['images'].get(first_cam_name)
                            if image_to_show is not None:
                                cv2.imshow(f"Camera: {first_cam_name}", image_to_show)
                                if cv2.waitKey(1) & 0xFF == ord('q'):
                                    break
                    else:
                        logging.warning(f"第 {i + 1} 帧未获取到同步数据 (超时)。")
                    time.sleep(0.1)
                if cv2: cv2.destroyAllWindows()

            elif run_mode == "record":
                logging.info("\n运行在 'record' 模式。将演示开始/停止保存数据。")

                output_folder_name = time.strftime("robot_data_%Y%m%d_%H%M%S")
                output_path = Path("dataset") / output_folder_name

                logging.info(f"数据将保存到: {output_path}")
                manager.start_save(str(output_path))

                logging.info("开始保存数据，持续 5 秒...")
                start_record_time = time.time()
                while time.time() - start_record_time < 5:
                    current_sync_data = manager.get_synchronized_data(timeout=0.1)
                    if current_sync_data and cv2 and manager.camera_configs:
                        first_cam_name = manager.camera_configs[0]['name']
                        image_to_show = current_sync_data['images'].get(first_cam_name)
                        if image_to_show is not None:
                            cv2.imshow(f"Live Feed: {first_cam_name}", image_to_show)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break
                    time.sleep(0.05)

                logging.info("停止保存数据。")
                manager.stop_save()

                logging.info("等待保存进程处理剩余数据...")
                time.sleep(2)
                if cv2: cv2.destroyAllWindows()

            logging.info("数据采集/保存演示完成。")

        else:
            logging.error("\n无法启动所有进程，请检查配置和设备连接。程序退出。")

    except KeyboardInterrupt:
        logging.info("\n用户中断程序。")
    except Exception as e:
        logging.critical(f"程序运行中发生未预期的错误: {e}", exc_info=True)
    finally:
        # --- 4. 断开所有设备连接并停止所有进程 ---
        if manager:
            manager.stop_processes()
            logging.info("所有设备已安全断开连接，所有进程已停止。程序结束。")