#!/usr/bin/env python3
# coding=utf-8

"""
进程管理器模块 (最终版)
=====================================
负责多进程架构下的进程创建、通信和数据同步。
该模块现在依赖于外部的 'camera_manager.py' 和 'ur_control.py' 来处理所有硬件交互。
"""

import sys
import time
import logging
import multiprocessing as mp
from multiprocessing import Process, Queue, Event, Manager
from multiprocessing.managers import DictProxy
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from queue import Empty
import csv
import json
from pathlib import Path

# --- 依赖导入 ---
# 导入外部摄像头管理器
try:
    from camera_manager import Camera, load_camera_config
except ImportError:
    logging.critical("无法导入 'camera_manager.py'。请确保该文件与 process_manager.py 在同一目录下。")
    sys.exit(1)

# 导入外部机械臂控制器
try:
    from ur_control import ArmController
except ImportError:
    logging.critical("无法导入 'ur_control.py'。请确保该文件与 process_manager.py 在同一目录下。")
    sys.exit(1)

# 导入 OpenCV (主要用于录制进程保存图像)
try:
    import cv2
except ImportError:
    logging.warning("OpenCV (cv2) 未安装。图像保存和显示功能将不可用。")
    cv2 = None

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(processName)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])


# --- 数据包定义 ---
class DataPacket:
    """用于进程间传递的数据包"""
    def __init__(self, data_type: str, timestamp: float, data: Any):
        self.data_type = data_type
        self.timestamp = timestamp
        self.data = data


# ==============================================================================
# 进程管理器主类
# ==============================================================================
class ProcessManager:
    """
    进程管理器，负责创建和管理各个子进程，协调数据流。
    """
    def __init__(self, main_config_path: str = "process_manager_config.json", mode: str = "eval"):
        self.logger = logging.getLogger("ProcessManager")
        self.main_config_path = main_config_path
        self.mode = mode.lower()
        if self.mode not in ["eval", "record"]:
            raise ValueError(f"无效的模式 '{self.mode}'。支持的模式为 'eval' 或 'record'。")

        # 配置参数
        self.ur_gripper_config_file: Optional[str] = None
        self.camera_config_file: Optional[str] = None
        self.camera_configs: List[Dict[str, Any]] = []
        self.arm_name: str = "UR5_Gripper"
        self.debug_mode: bool = False

        if not self._load_main_config():
            raise ValueError(f"无法加载主配置文件 '{main_config_path}' 或其引用的子配置。")

        # 进程和通信
        self.processes: Dict[str, Process] = {}
        self.arm_queue = Queue(maxsize=10)
        self.camera_queues = {cam['name']: Queue(maxsize=90) for cam in self.camera_configs}
        self.sync_queue = Queue(maxsize=5)
        self.display_queue = Queue(maxsize=5)
        self.save_queue = Queue()
        self.stop_event = Event()
        
        # 共享状态
        self.manager = Manager()
        self.shared_state: DictProxy = self.manager.dict()
        self.shared_state['running'] = False
        self.shared_state['sync_data'] = None
        self.shared_state['save_mode'] = False
        self.shared_state['save_path'] = None

    def _load_main_config(self) -> bool:
        """从主配置文件加载子配置文件路径及其他全局配置。"""
        try:
            with open(self.main_config_path, 'r', encoding='utf-8') as f:
                main_config = json.load(f)
            
            self.ur_gripper_config_file = main_config.get("ur_gripper_config_file")
            self.camera_config_file = main_config.get("camera_config_file")
            self.arm_name = main_config.get("arm_name", "UR5_Gripper")
            self.debug_mode = main_config.get("debug_mode", False)

            if not all([self.ur_gripper_config_file, self.camera_config_file]):
                self.logger.error("主配置文件缺少必要的子配置路径 (ur_gripper_config_file, camera_config_file)。")
                return False
            
            self.logger.info(f"主配置加载成功: 机器人配置='{self.ur_gripper_config_file}', 摄像头配置='{self.camera_config_file}'")
            
            self.camera_configs = load_camera_config(self.camera_config_file)
            if self.camera_configs is None:
                self.logger.error(f"无法从配置文件 '{self.camera_config_file}' 加载摄像头配置。")
                return False
            return True
        except Exception as e:
            self.logger.error(f"加载主配置时出错: {e}")
            return False

    def start_processes(self) -> bool:
        """启动所有子进程"""
        try:
            self.logger.info(f"正在启动所有进程 (模式: {self.mode})...")
            self.shared_state['running'] = True

            # 1. 启动机械臂数据采集进程
            arm_process = Process(target=self._arm_process_worker, name="ArmProcess", args=(self.ur_gripper_config_file, self.debug_mode, self.arm_queue, self.stop_event))
            arm_process.start()
            self.processes['arm'] = arm_process

            # 2. 启动摄像头数据采集进程
            for cam_config in self.camera_configs:
                cam_name = cam_config['name']
                camera_process = Process(target=self._camera_process_worker, name=f"CameraProcess-{cam_name}", args=(cam_config, self.debug_mode, self.camera_queues[cam_name], self.stop_event))
                camera_process.start()
                self.processes[f'camera_{cam_name}'] = camera_process

            # 3. 启动数据同步进程
            sync_process = Process(target=self._sync_process_worker, name="SyncProcess", args=(self.arm_queue, self.camera_queues, self.sync_queue, self.stop_event))
            sync_process.start()
            self.processes['sync'] = sync_process

            # 4. 启动数据路由进程
            router_process = Process(target=self._data_router_process_worker, name="DataRouterProcess", args=(self.mode, self.sync_queue, self.display_queue, self.save_queue, self.stop_event, self.shared_state))
            router_process.start()
            self.processes['data_router'] = router_process

            # 5. 启动数据保存进程
            recorder_process = Process(target=self._data_record_process_worker, name="RecordProcess", args=(self.save_queue, self.stop_event, self.arm_name, list(self.camera_queues.keys()), self.shared_state))
            recorder_process.start()
            self.processes['data_recorder'] = recorder_process

            self.logger.info(f"所有进程 ({len(self.processes)}个) 已启动。")
            return True
        except Exception as e:
            self.logger.exception(f"启动进程时发生异常: {e}")
            self.stop_processes()
            return False

    def stop_processes(self) -> None:
        """停止所有子进程"""
        if not self.shared_state.get('running', False): return
        self.logger.info("正在停止所有进程...")
        self.shared_state['running'] = False
        self.stop_event.set()

        for name, process in self.processes.items():
            if process.is_alive():
                self.logger.info(f"等待进程 '{name}' 结束...")
                process.join(timeout=3.0)
                if process.is_alive():
                    self.logger.warning(f"进程 '{name}' 未在3秒内响应，强制终止。")
                    process.terminate()
        
        self.processes.clear()
        try:
            self.manager.shutdown()
        except Exception as e:
            self.logger.warning(f"关闭共享管理器时出错: {e}")
        self.logger.info("所有进程已停止。")

    def get_synchronized_data(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        """从同步队列获取一帧同步后的数据"""
        if not self.shared_state.get('running', False): return None
        try:
            if self.mode == "eval":
                return self.display_queue.get(timeout=timeout)
            elif self.mode == "record":
                return self.shared_state.get('sync_data')
            return None
        except Empty:
            return None

    def start_save(self, save_path: str) -> None:
        """开始数据保存"""
        if not self.shared_state.get('running', False): return
        save_path_obj = Path(save_path)
        save_path_obj.mkdir(parents=True, exist_ok=True)
        self.shared_state['save_path'] = str(save_path_obj.resolve())
        self.shared_state['save_mode'] = True
        self.logger.info(f"已设置保存模式为 True，路径: {self.shared_state['save_path']}")

    def stop_save(self) -> None:
        """停止数据保存"""
        if not self.shared_state.get('running', False): return
        self.shared_state['save_mode'] = False
        self.shared_state['save_path'] = None
        self.logger.info("已设置保存模式为 False。")

    # ==========================================================
    # 进程工作函数 (静态方法)
    # ==========================================================
    @staticmethod
    def _arm_process_worker(ur_gripper_config_path: str, debug_mode: bool, output_queue: Queue, stop_event: Event) -> None:
        """机械臂数据采集进程的工作函数"""
        logger = logging.getLogger("ArmProcess")
        logger.info("进程已启动。")
        arm_controller: Optional[ArmController] = None
        try:
            arm_controller = ArmController(ur_gripper_config_path, debug_mode)
            if not arm_controller.connect(): return
            logger.info("机械臂已连接，开始数据采集。")
            while not stop_event.is_set():
                arm_data = arm_controller.read_joint_state()
                timestamp = arm_data.pop('timestamp', time.time())
                packet = DataPacket('arm', timestamp, arm_data)
                try:
                    if output_queue.full(): output_queue.get_nowait()
                    output_queue.put(packet, block=False)
                except Empty: pass
                time.sleep(0.01)
        except Exception as e:
            logger.exception(f"进程异常: {e}")
        finally:
            if arm_controller: arm_controller.disconnect()
            logger.info("进程已结束。")

    @staticmethod
    def _camera_process_worker(camera_config: Dict[str, Any], debug_mode: bool, output_queue: Queue, stop_event: Event) -> None:
        """摄像头数据采集进程的工作函数"""
        cam_name = camera_config["name"]
        logger = logging.getLogger(f"CameraProcess[{cam_name}]")
        logger.info("进程已启动。")
        camera: Optional[Camera] = None
        try:
            camera = Camera(**camera_config)
            if not camera.connect(): return
            logger.info("摄像头已连接，开始数据采集。")
            while not stop_event.is_set():
                frame, timestamp = camera.capture_frame()
                if frame is None:
                    if not camera.is_connected:
                        logger.error("连接已断开，尝试重新连接...")
                        if not camera.connect():
                            logger.error("无法重新连接，进程终止。")
                            break
                    time.sleep(0.05)
                    continue
                packet = DataPacket(cam_name, timestamp, frame)
                try:
                    if output_queue.full(): output_queue.get_nowait()
                    output_queue.put(packet, block=False)
                except Empty: pass
        except Exception as e:
            logger.exception(f"进程异常: {e}")
        finally:
            if camera: camera.disconnect()
            logger.info("进程已结束。")

    @staticmethod
    def _sync_process_worker(arm_queue: Queue, camera_queues: Dict[str, Queue], output_queue: Queue, stop_event: Event) -> None:
        """数据同步进程的工作函数"""
        # (此函数逻辑复杂且与外部模块无关，保持原样)
        logger = logging.getLogger("SyncProcess")
        logger.info("进程已启动。")
        arm_buffer: List[DataPacket] = []
        camera_buffers: Dict[str, List[DataPacket]] = {name: [] for name in camera_queues.keys()}
        
        ARM_BUFFER_SIZE, CAMERA_BUFFER_SIZE = 30, 60
        CAM_MAX_TIME_DIFF, ARM_MAX_TIME_DIFF = 0.050, 0.020

        try:
            while not stop_event.is_set():
                while not arm_queue.empty(): arm_buffer.append(arm_queue.get_nowait())
                for name, q in camera_queues.items():
                    while not q.empty(): camera_buffers[name].append(q.get_nowait())
                
                arm_buffer = arm_buffer[-ARM_BUFFER_SIZE:]
                for name in camera_buffers: camera_buffers[name] = camera_buffers[name][-CAMERA_BUFFER_SIZE:]

                if not arm_buffer or any(not buf for buf in camera_buffers.values()):
                    time.sleep(0.005)
                    continue

                ref_cam_name = list(camera_buffers.keys())[0]
                found_sync_set = False
                
                for ref_packet in reversed(camera_buffers[ref_cam_name]):
                    t_ref = ref_packet.timestamp
                    current_selection = {ref_cam_name: ref_packet}
                    
                    all_matched = all(
                        any(abs(p.timestamp - t_ref) <= CAM_MAX_TIME_DIFF for p in camera_buffers[other_name])
                        for other_name in list(camera_buffers.keys())[1:]
                    )
                    
                    if all_matched:
                        for other_name in list(camera_buffers.keys())[1:]:
                            current_selection[other_name] = min(camera_buffers[other_name], key=lambda p: abs(p.timestamp - t_ref))
                        found_sync_set = True
                        break
                
                if not found_sync_set: continue

                avg_cam_ts = np.mean([p.timestamp for p in current_selection.values()])
                closest_arm_packet = min(arm_buffer, key=lambda p: abs(p.timestamp - avg_cam_ts))
                
                if abs(closest_arm_packet.timestamp - avg_cam_ts) > ARM_MAX_TIME_DIFF: continue

                sync_data = {
                    'timestamp': avg_cam_ts,
                    'arm_data': closest_arm_packet.data,
                    'arm_timestamp': closest_arm_packet.timestamp,
                    'images': {name: packet.data for name, packet in current_selection.items()},
                    'images_timestamps': {name: packet.timestamp for name, packet in current_selection.items()}
                }
                
                try:
                    if output_queue.full(): output_queue.get_nowait()
                    output_queue.put(sync_data, block=False)
                    arm_buffer = [p for p in arm_buffer if p.timestamp > closest_arm_packet.timestamp]
                    for name, p in current_selection.items():
                        camera_buffers[name] = [cb for cb in camera_buffers[name] if cb.timestamp > p.timestamp]
                except Empty: pass
        except Exception as e:
            logger.exception(f"进程异常: {e}")
        finally:
            logger.info("进程已结束。")

    @staticmethod
    def _data_router_process_worker(mode: str, sync_queue: Queue, display_queue: Queue, save_queue: Queue, stop_event: Event, shared_state: DictProxy) -> None:
        """数据路由进程的工作函数"""
        # (此函数逻辑与外部模块无关，保持原样)
        logger = logging.getLogger("DataRouterProcess")
        logger.info("进程已启动。")
        try:
            while not stop_event.is_set():
                try:
                    sync_data = sync_queue.get(timeout=0.1)
                    if mode == "eval":
                        if display_queue.full(): display_queue.get_nowait()
                        display_queue.put(sync_data, block=False)
                    elif mode == "record":
                        shared_state['sync_data'] = sync_data
                    if shared_state.get('save_mode', False):
                        if save_queue.full(): save_queue.get_nowait()
                        save_queue.put(sync_data, block=False)
                except Empty: continue
        except Exception as e:
            logger.exception(f"进程异常: {e}")
        finally:
            logger.info("进程已结束。")

    @staticmethod
    def _data_record_process_worker(save_queue: Queue, stop_event: Event, arm_name: str, camera_names: List[str], shared_state: DictProxy) -> None:
        """数据保存进程的工作函数"""
        # (此函数逻辑与外部模块无关，保持原样)
        logger = logging.getLogger("RecordProcess")
        logger.info("进程已启动。")
        if cv2 is None:
            logger.critical("OpenCV未安装，无法保存图像，进程终止。")
            return

        active_save_path: Optional[Path] = None
        counters = {}
        def reset_counters(): nonlocal counters; counters = {'arm': 0, **{name: 0 for name in camera_names}}
        reset_counters()

        try:
            while not stop_event.is_set():
                save_mode = shared_state.get('save_mode', False)
                save_path_str = shared_state.get('save_path')
                
                if not save_mode or not save_path_str:
                    if active_save_path: logger.info(f"保存停止。总计: {counters}"); active_save_path = None; reset_counters()
                    time.sleep(0.1); continue
                
                new_path = Path(save_path_str)
                if active_save_path != new_path: active_save_path = new_path; reset_counters(); logger.info(f"开始保存到: {active_save_path}")

                try:
                    data = save_queue.get(timeout=0.1)
                    for cam, img in data.get('images', {}).items():
                        cam_dir = active_save_path / "camera" / cam
                        cam_dir.mkdir(parents=True, exist_ok=True)
                        counters[cam] += 1
                        cv2.imwrite(str(cam_dir / f"{counters[cam]:06d}.jpg"), img)
                    
                    if 'arm_data' in data:
                        arm_dir = active_save_path / arm_name
                        arm_dir.mkdir(parents=True, exist_ok=True)
                        arm_file = arm_dir / "joint_data.csv"
                        is_new = not arm_file.exists()
                        with open(arm_file, 'a', newline='') as f:
                            writer = csv.writer(f)
                            js = data['arm_data']['joint_state']
                            if is_new: writer.writerow(["frame_id", "timestamp"] + [f"j{i}" for i in range(len(js))])
                            counters['arm'] += 1
                            writer.writerow([counters['arm'], data['timestamp']] + js.tolist())
                except Empty: continue
        except Exception as e:
            logger.exception(f"进程异常: {e}")
        finally:
            logger.info("进程已结束。")


# --- 示例用法 ---
if __name__ == '__main__':
    logging.info("这是一个模块，请在您的主应用程序中导入并使用 ProcessManager。")
    logging.info("以下为简单的演示流程：")

    try:
        manager = ProcessManager(mode="eval")
        manager.start_processes()

        logging.info("主进程开始运行。按 Ctrl+C 停止。")
        
        save_dir = Path("recorded_data") / time.strftime("%Y%m%d_%H%M%S")
        logging.info(f"将在3秒后开始保存数据到 '{save_dir}'，持续5秒。")
        time.sleep(3)
        manager.start_save(str(save_dir))
        
        start_time = time.time()
        while time.time() - start_time < 5:
            sync_data = manager.get_synchronized_data(timeout=0.1)
            if sync_data:
                arm_pos = sync_data['arm_data']['joint_state']
                logging.info(f"主进程收到同步数据: Arm[0]={arm_pos[0]:.3f}, 图像数={len(sync_data['images'])}")
                if cv2:
                    for name, img in sync_data['images'].items(): cv2.imshow(name, img)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
            else:
                logging.info("主进程等待数据...")

        manager.stop_save()
        logging.info("保存已停止。继续运行5秒...")
        time.sleep(5)

    except (KeyboardInterrupt, ValueError) as e:
        logging.info(f"程序中断或初始化失败: {e}")
    finally:
        if 'manager' in locals() and manager:
            logging.info("正在关闭 ProcessManager...")
            manager.stop_processes()
        if cv2: cv2.destroyAllWindows()
        logging.info("程序结束。")