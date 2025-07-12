# utils.py (修正后的版本)
from typing import List, Dict, Any
import numpy as np
# from datasets import ... # 不再需要从 datasets 导入这些类了

def build_lerobot_features(camera_names: List[str], action_dim: int, state_dim: int, use_videos: bool = True) -> Dict[str, Any]:
    """
    根据硬件配置构建 LeRobotDataset 的 Features 字典。
    返回一个普通的 Python 字典。
    """
    image_dtype = "video" if use_videos else "image"

    features = {
        'action': {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": None  # 或者一个具体的名称列表
        },
        'observation.state': {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": None  # 或者一个具体的名称列表
        },
    }

    # 为摄像头动态添加 features
    # 注意：lerobot 期望扁平化的键，例如 'observation.images.my_camera'
    for cam_name in camera_names:
        features[f"observation.images.{cam_name}"] = {
            "dtype": image_dtype,
            "shape": (480, 640, 3),  # <-- 重要：请替换为你的实际摄像头分辨率 (高度, 宽度, 通道数)
            "names": ["height", "width", "channels"],
        }
    
    # 根据 lerobot 的要求，最好将 observation 字典扁平化
    # 修正后的代码已经直接创建了扁平化的键，所以不需要下面的转换
    # 但是我们保留这种逻辑以供理解
    
    # 示例：
    # unflattened = { 'observation': { 'state': {...}, 'cam1': {...} } }
    # flattened = { 'observation.state': {...}, 'observation.cam1': {...} }
    # lerobot 期望的是扁平化的字典。

    return features

# --- 对第二个函数的小小修正建议 ---

def transform_data_to_lerobot_frame(sync_data: Dict[str, Any], action: np.ndarray) -> Dict[str, Any]:
    """
    将你的同步数据包转换为 LeRobotDataset.add_frame 所需的扁平字典格式。
    """
    frame = {
        'action': action.astype(np.float32),
        'observation.state': sync_data['arm_data']['joint_state'].astype(np.float32)
    }

    # 添加图像信息，使用与 features 字典中完全一致的键
    for cam_name, image_data in sync_data['images'].items():
        frame[f"observation.images.{cam_name}"] = image_data

    return frame