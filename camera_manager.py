import cv2
import time
import logging
import threading
import numpy as np
import json
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None
    logging.warning("pyrealsense2 库未安装，RealSense 相机功能将不可用。")
    logging.warning("请运行 'pip install pyrealsense2' 进行安装。")


class Camera:
    """
    单个摄像头类，负责与摄像头设备通信和捕获图像。
    支持标准 USB 摄像头 (OpenCV) 和 Intel RealSense 摄像头 (通过序列号)。
    """
    
    # --- MODIFIED: 更新 __init__ 签名以接受 'type' 参数 ---
    def __init__(self, name: str, camera_id: Union[int, str], type: str = 'opencv', width: int = 640, height: int = 480, fps: int = 30):
        """
        初始化摄像头
        
        参数:
            name: 摄像头名称
            camera_id: 摄像头标识。对于 type='realsense'，这是序列号；对于 type='opencv'，这是设备索引。
            type: 摄像头类型, 'opencv' 或 'realsense'
            width: 捕获图像宽度
            height: 捕获图像高度
            fps: 摄像头帧率
        """
        self.logger = logging.getLogger(f"Camera[{name}]")
        self.name = name
        self.camera_id = camera_id
        self.type = type.lower()
        self.width = width
        self.height = height
        self.fps = fps
        
        # --- MODIFIED: 根据 'type' 判断摄像头类型 ---
        self.is_realsense = (self.type == 'realsense')
        if self.is_realsense:
            if rs is None:
                raise ImportError(f"摄像头 '{name}' 配置为realsense，但 pyrealsense2 库不可用。")
            self.logger.info(f"已配置为 RealSense 摄像头, 序列号: {self.camera_id}")
        
        self.cap = None
        self.rs_pipeline = None
        self.rs_config = None

        self.is_connected = False
        self.current_frame = None
        self.frame_count = 0
        self.last_frame_time = 0
        
        self.logger.info(f"初始化摄像头: Name={name}, Type={self.type}, ID={camera_id}, Res={width}x{height}, FPS={fps}")
        
    def connect(self) -> bool:
        if self.is_connected:
            self.logger.warning("摄像头已连接，忽略请求")
            return True
        
        try:
            if self.is_realsense:
                return self._connect_realsense()
            else:
                return self._connect_opencv()
        except Exception as e:
            self.logger.error(f"连接摄像头时发生未知错误: {e}")
            self.disconnect()
            return False

    # --- MODIFIED: 更新 _connect_realsense 以使用序列号 ---
    def _connect_realsense(self) -> bool:
        """内部方法：连接到指定序列号的 RealSense 摄像头"""
        self.logger.info(f"正在连接 RealSense 摄像头, 序列号: {self.camera_id}...")
        try:
            self.rs_pipeline = rs.pipeline()
            self.rs_config = rs.config()
            
            # 关键步骤：启用指定序列号的设备
            self.rs_config.enable_device(str(self.camera_id))
            
            # 配置流
            self.rs_config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            
            profile = self.rs_pipeline.start(self.rs_config)
            
            color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
            actual_res = (color_stream.width(), color_stream.height())
            actual_fps = color_stream.fps()
            
            self.logger.info(f"RealSense 摄像头 ({self.camera_id}) 连接成功。")
            self.logger.info(f"请求分辨率/FPS: {self.width}x{self.height}@{self.fps}FPS")
            self.logger.info(f"实际分辨率/FPS: {actual_res[0]}x{actual_res[1]}@{actual_fps}FPS")

            self.width, self.height = actual_res
            self.fps = actual_fps
            
            for _ in range(5): self.rs_pipeline.wait_for_frames()

            self.is_connected = True
            return True
        except RuntimeError as e:
            # 捕获更具体的 RealSense 错误
            self.logger.error(f"连接 RealSense ({self.camera_id}) 失败: {e}")
            self.logger.error("请检查: 1. 序列号是否正确？ 2. 相机是否被其他程序占用？ 3. 相机是否已连接？")
            if self.rs_pipeline: self.rs_pipeline = None
            if self.rs_config: self.rs_config = None
            return False
        except Exception as e:
            self.logger.error(f"连接 RealSense ({self.camera_id}) 时发生未知错误: {e}")
            if self.rs_pipeline: self.rs_pipeline = None
            if self.rs_config: self.rs_config = None
            return False


    def _connect_opencv(self) -> bool:
        # (这部分代码保持不变)
        self.logger.info(f"正在连接标准摄像头: {self.camera_id}")
        self.cap = cv2.VideoCapture(self.camera_id)
        
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        if not self.cap.isOpened():
            self.logger.error(f"无法连接到摄像头: {self.camera_id}")
            return False
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.logger.error("无法从摄像头读取图像")
            self.cap.release()
            return False
        self.is_connected = True
        # ... (其余部分省略，与之前相同)
        return True

    # 其余的 Camera 类方法 (disconnect, capture_frame, etc.) 保持不变

    def disconnect(self) -> None:
        """断开与摄像头的连接"""
        if not self.is_connected:
            return
            
        self.logger.info(f"正在断开摄像头 '{self.name}' 的连接")
        if self.is_realsense:
            if self.rs_pipeline:
                self.rs_pipeline.stop()
                self.rs_pipeline = None
                self.rs_config = None
        else:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        
        self.is_connected = False
        
    def capture_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """捕获一帧图像"""
        if not self.is_connected:
            self.logger.warning("摄像头未连接，无法捕获图像")
            return None, 0.0
            
        try:
            if self.is_realsense:
                frames = self.rs_pipeline.wait_for_frames()
                timestamp = time.time()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    self.logger.warning("从 RealSense 未获取到彩色帧")
                    return None, 0.0
                frame = np.asanyarray(color_frame.get_data())
            else:
                ret, frame = self.cap.read()
                timestamp = time.time()
                if not ret or frame is None:
                    self.logger.warning("从标准摄像头读取图像失败")
                    return None, 0.0

            self.current_frame = frame
            self.frame_count += 1
            self.last_frame_time = timestamp
            return frame, timestamp

        except Exception as e:
            self.logger.error(f"捕获图像时出错: {e}")
            if self.is_realsense and "Frame didn't arrive" in str(e):
                self.logger.error("RealSense 帧超时，可能需要重置设备。")
            return None, 0.0
    
    # ... (get_resolution, set_resolution 等方法保持不变)


class CameraManager:
    """摄像头管理类，负责管理多个摄像头"""
    
    def __init__(self):
        self.logger = logging.getLogger("CameraManager")
        self.cameras = {}
        self.logger.info("初始化摄像头管理器")
        
    # --- MODIFIED: 更新 add_camera 签名以匹配 Camera ---
    def add_camera(self, name: str, camera_id: Union[int, str], type: str = 'opencv', width: int = 640, height: int = 480, fps: int = 30) -> bool:
        """
        添加摄像头
        """
        if name in self.cameras:
            self.logger.warning(f"名称为 '{name}' 的摄像头已存在")
            return False
            
        try:
            # --- MODIFIED: 将所有参数传递给 Camera 构造函数 ---
            camera = Camera(name=name, camera_id=camera_id, type=type, width=width, height=height, fps=fps)
            self.cameras[name] = camera
            self.logger.info(f"添加摄像头: {name}")
            return True
        except Exception as e:
            self.logger.error(f"添加摄像头 '{name}' 时出错: {e}")
            return False
            
    # ... (CameraManager 的其余方法保持不变, 因为主程序中的 `**cam_conf` 会自动处理新参数)


# --- JSON 配置加载函数需要稍作修改以验证 'type' 字段 ---
def load_camera_config(config_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
    """从 JSON 文件加载摄像头配置"""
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
                logging.error(f"配置文件中第 {i+1} 个摄像头配置不是字典格式。")
                return None
            
            # --- MODIFIED: 更新验证逻辑 ---
            required_keys = ["name", "camera_id", "width", "height", "fps"]
            if not all(key in cam_config for key in required_keys):
                logging.error(f"配置 {i+1} 缺少必要字段。需要: {required_keys}, 当前: {cam_config.keys()}")
                return None
            
            # 自动为旧格式的配置添加 'type'='opencv'
            if 'type' not in cam_config:
                cam_config['type'] = 'opencv'
                logging.warning(f"配置 '{cam_config['name']}' 未指定 'type'，默认为 'opencv'")

        return config_data
            
    except Exception as e:
        logging.error(f"加载或验证配置文件 '{config_path}' 时出错: {e}")
        return None