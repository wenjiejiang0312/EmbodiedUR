# process_manager.py

#!/usr/bin/env python3
# coding=utf-8

"""
进程管理器模块 (最终版，含健康检查)
=====================================
负责多进程架构下的进程创建、通信和数据同步。
该模块现在依赖于外部的 'camera_manager.py' 和 'ur_control.py' 来处理所有硬件交互。
新增了 check_processes_health 方法用于监控核心进程状态。
数据保存格式已修改为兼容 diffusion-policy 的 Zarr+MP4 格式。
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
import json
from pathlib import Path

import zarr
try:
    import imageio
except ImportError:
    logging.critical("无法导入 'imageio'。请运行 'pip install imageio imageio-ffmpeg'。")
    sys.exit(1)

try:
    from camera_manager import Camera, load_camera_config
except ImportError:
    logging.critical("无法导入 'camera_manager.py'。请确保该文件与 process_manager.py 在同一目录下。")
    sys.exit(1)

try:
    from ur_control import ArmController
except ImportError:
    logging.critical("无法导入 'ur_control.py'。请确保该文件与 process_manager.py 在同一目录下。")
    sys.exit(1)

try:
    import cv2
except ImportError:
    logging.warning("OpenCV (cv2) 未安装。图像显示功能将不可用，但保存功能仍可通过 imageio 工作。")
    cv2 = None

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(processName)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])

class DataPacket:
    def __init__(self, data_type: str, timestamp: float, data: Any):
        self.data_type = data_type
        self.timestamp = timestamp
        self.data = data

class ProcessManager:
    def __init__(self, main_config_path: str = "process_manager_config.json", mode: str = "record"):
        self.logger = logging.getLogger("ProcessManager")
        self.main_config_path = main_config_path
        self.mode = mode.lower()
        if self.mode not in ["eval", "record"]:
            raise ValueError(f"无效的模式 '{self.mode}'。支持的模式为 'eval' 或 'record'。")

        self.ur_gripper_config_file: Optional[str] = None
        self.camera_config_file: Optional[str] = None
        self.camera_configs: List[Dict[str, Any]] = []
        self.arm_name: str = "UR5_Gripper"
        self.debug_mode: bool = False
        self.video_fps: int = 30

        if not self._load_main_config():
            raise ValueError(f"无法加载主配置文件 '{main_config_path}' 或其引用的子配置。")

        self.processes: Dict[str, Process] = {}
        self.arm_queue = Queue(maxsize=10)
        self.camera_queues = {cam['name']: Queue(maxsize=90) for cam in self.camera_configs}
        self.sync_queue = Queue(maxsize=5)
        self.display_queue = Queue(maxsize=5)
        self.save_queue = Queue()
        self.stop_event = Event()
        
        self.action_queue = Queue(maxsize=5)

        self.manager = Manager()
        self.shared_state: DictProxy = self.manager.dict()
        self.shared_state['running'] = False
        self.shared_state['sync_data'] = None
        self.shared_state['save_mode'] = False
        self.shared_state['save_path'] = None

    def _load_main_config(self) -> bool:
        try:
            with open(self.main_config_path, 'r', encoding='utf-8') as f:
                main_config = json.load(f)
            
            self.ur_gripper_config_file = main_config.get("ur_gripper_config_file")
            self.camera_config_file = main_config.get("camera_config_file")
            self.arm_name = main_config.get("arm_name", "UR5_Gripper")
            self.debug_mode = main_config.get("debug_mode", False)
            self.video_fps = main_config.get("video_fps", 30)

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
        try:
            self.logger.info(f"正在启动所有进程 (模式: {self.mode})...")
            self.shared_state['running'] = True
            
            recorder_args = (self.save_queue, self.stop_event, list(self.camera_queues.keys()), self.shared_state, self.video_fps)

            all_processes_to_start = {
                'arm': (self._arm_process_worker, (self.ur_gripper_config_file, self.debug_mode, self.arm_queue, self.action_queue, self.stop_event)),
                'sync': (self._sync_process_worker, (self.arm_queue, self.camera_queues, self.sync_queue, self.stop_event)),
                'data_router': (self._data_router_process_worker, (self.mode, self.sync_queue, self.display_queue, self.save_queue, self.stop_event, self.shared_state)),
                'data_recorder': (self._data_record_process_worker, recorder_args)
            }
            for cam_config in self.camera_configs:
                cam_name = cam_config['name']
                all_processes_to_start[f'camera_{cam_name}'] = (self._camera_process_worker, (cam_config, self.debug_mode, self.camera_queues[cam_name], self.stop_event))

            for name, (target, args) in all_processes_to_start.items():
                process_name = name.replace('_', ' ').title().replace(' ', '') + "Process"
                process = Process(target=target, name=process_name, args=args)
                process.start()
                self.processes[name.split('_')[0] if '_' in name else name] = process

            self.logger.info(f"所有进程 ({len(self.processes)}个) 已启动。")
            return True
        except Exception as e:
            self.logger.exception(f"启动进程时发生异常: {e}")
            self.stop_processes()
            return False

    def check_processes_health(self) -> bool:
        if not self.shared_state.get('running', False):
            self.logger.warning("进程管理器未运行，无法检查健康状态。")
            return False

        all_alive = True
        for name, process in self.processes.items():
            if name.startswith('arm') or name.startswith('camera'):
                if not process.is_alive():
                    self.logger.error(f"!!! 健康检查失败: 核心进程 '{process.name}' (PID: {process.pid}) 已意外终止！")
                    all_alive = False
        
        if all_alive:
            self.logger.debug("健康检查通过：所有核心数据采集进程都在运行。")
        return all_alive

    def stop_processes(self) -> None:
        if not self.shared_state.get('running', False): return
        self.logger.info("正在停止所有进程...")
        self.shared_state['running'] = False
        self.stop_event.set()

        for name, process in self.processes.items():
            if process.is_alive():
                self.logger.info(f"等待进程 '{process.name}' 结束...")
                process.join(timeout=3.0)
                if process.is_alive():
                    self.logger.warning(f"进程 '{process.name}' 未在3秒内响应，强制终止。")
                    process.terminate()
        
        self.processes.clear()
        try:
            self.manager.shutdown()
        except Exception as e:
            self.logger.warning(f"关闭共享管理器时出错: {e}")
        self.logger.info("所有进程已停止。")

    def get_synchronized_data(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        if not self.shared_state.get('running', False): return None
        try:
            return self.display_queue.get(timeout=timeout)
        except Empty:
            return None

    def send_action(self, action: np.ndarray) -> None:
        """将动作指令发送到 ArmProcess。"""
        if not self.shared_state.get('running', False): return
        try:
            # 使用非阻塞的put，如果队列满了就丢弃旧的动作
            if self.action_queue.full():
                self.action_queue.get_nowait()
            self.action_queue.put_nowait(action)
        except Empty:
            pass
        except Exception as e:
            self.logger.warning(f"发送动作时出错: {e}")

    def start_save(self, save_path: str) -> None:
        if not self.shared_state.get('running', False): return
        save_path_obj = Path(save_path)
        save_path_obj.mkdir(parents=True, exist_ok=True)
        self.shared_state['save_path'] = str(save_path_obj.resolve())
        self.shared_state['save_mode'] = True
        self.logger.info(f"已设置保存模式为 True，路径: {self.shared_state['save_path']}")

    def stop_save(self) -> None:
        if not self.shared_state.get('running', False): return
        self.shared_state['save_mode'] = False
        self.logger.info("已设置保存模式为 False。")
        
    @staticmethod
    def _arm_process_worker(
        ur_gripper_config_path: str, 
        debug_mode: bool, 
        output_queue: Queue, 
        action_queue: Queue,
        stop_event: Event
    ) -> None:
        logger = logging.getLogger("ArmProcess")
        logger.info("进程已启动。")
        arm_controller: Optional[ArmController] = None
        try:
            arm_controller = ArmController(ur_gripper_config_path, debug_mode)
            if not arm_controller.connect():
                logger.error("硬件连接失败，进程将退出。")
                return
            logger.info("机械臂已连接，进入主循环。")
            
            while not stop_event.is_set():
                try:
                    action = action_queue.get_nowait()
                    if action is not None:
                        arm_controller.execute_action(action)
                except Empty:
                    pass

                arm_data = arm_controller.read_joint_state()
                timestamp = arm_data.pop('timestamp', time.time())
                packet = DataPacket('arm', timestamp, arm_data)
                
                try:
                    if output_queue.full(): output_queue.get_nowait()
                    output_queue.put(packet, block=False)
                except Empty: 
                    pass
                
                time.sleep(0.005)
                
        except Exception as e:
            logger.exception(f"进程发生未捕获的异常: {e}")
        finally:
            if arm_controller: 
                arm_controller.disconnect()
            logger.info("进程已结束。")

    @staticmethod
    def _camera_process_worker(camera_config: Dict[str, Any], debug_mode: bool, output_queue: Queue, stop_event: Event) -> None:
        cam_name = camera_config["name"]
        logger = logging.getLogger(f"CameraProcess[{cam_name}]")
        logger.info("进程已启动。")
        camera: Optional[Camera] = None
        try:
            camera = Camera(**camera_config)
            if not camera.connect():
                logger.error("硬件连接失败，进程将退出。")
                return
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
            logger.exception(f"进程发生未捕获的异常: {e}")
        finally:
            if camera: camera.disconnect()
            logger.info("进程已结束。")

    @staticmethod
    def _sync_process_worker(arm_queue: Queue, camera_queues: Dict[str, Queue], output_queue: Queue, stop_event: Event) -> None:
        logger = logging.getLogger("SyncProcess")
        logger.info("进程已启动。")
        arm_buffer: List[DataPacket] = []
        camera_buffers: Dict[str, List[DataPacket]] = {name: [] for name in camera_queues.keys()}
        
        ARM_BUFFER_SIZE, CAMERA_BUFFER_SIZE = 30, 60
        CAM_MAX_TIME_DIFF, ARM_MAX_TIME_DIFF = 0.05, 0.05

        try:
            while not stop_event.is_set():
                while not arm_queue.empty(): arm_buffer.append(arm_queue.get_nowait())
                for name, q in camera_queues.items():
                    while not q.empty(): camera_buffers[name].append(q.get_nowait())
                
                arm_buffer = arm_buffer[-ARM_BUFFER_SIZE:]
                for name in camera_buffers: camera_buffers[name] = camera_buffers[name][-CAMERA_BUFFER_SIZE:]

                if not arm_buffer or any(not buf for buf in camera_buffers.values()):
                    time.sleep(0.005); continue

                ref_cam_name = list(camera_buffers.keys())[0]
                
                for ref_packet in reversed(camera_buffers[ref_cam_name]):
                    t_ref = ref_packet.timestamp
                    current_selection = {ref_cam_name: ref_packet}
                    
                    all_cams_matched = True
                    for other_name in list(camera_buffers.keys())[1:]:
                        match = min(camera_buffers[other_name], key=lambda p: abs(p.timestamp - t_ref), default=None)
                        if match and abs(match.timestamp - t_ref) <= CAM_MAX_TIME_DIFF:
                            current_selection[other_name] = match
                        else:
                            all_cams_matched = False; break
                    
                    if all_cams_matched:
                        avg_cam_ts = np.mean([p.timestamp for p in current_selection.values()])
                        closest_arm_packet = min(arm_buffer, key=lambda p: abs(p.timestamp - avg_cam_ts), default=None)
                        
                        if closest_arm_packet and abs(closest_arm_packet.timestamp - avg_cam_ts) <= ARM_MAX_TIME_DIFF:
                            sync_data = {
                                'timestamp': avg_cam_ts, 'arm_data': closest_arm_packet.data,
                                'images': {name: packet.data for name, packet in current_selection.items()}
                            }
                            
                            try:
                                if output_queue.full(): output_queue.get_nowait()
                                output_queue.put(sync_data, block=False)
                                
                                arm_buffer = [p for p in arm_buffer if p.timestamp > closest_arm_packet.timestamp]
                                for name, p in current_selection.items():
                                    camera_buffers[name] = [cb for cb in camera_buffers[name] if cb.timestamp > p.timestamp]
                                break
                            except Empty: pass
                time.sleep(0.002)
        except Exception as e:
            logger.exception(f"进程发生未捕获的异常: {e}")
        finally:
            logger.info("进程已结束。")

    @staticmethod
    def _data_router_process_worker(mode: str, sync_queue: Queue, display_queue: Queue, save_queue: Queue, stop_event: Event, shared_state: DictProxy) -> None:
        logger = logging.getLogger("DataRouterProcess")
        logger.info("进程已启动。")
        try:
            while not stop_event.is_set():
                try:
                    sync_data = sync_queue.get(timeout=0.1)
                    if display_queue.full(): display_queue.get_nowait()
                    display_queue.put(sync_data, block=False)
                    if shared_state.get('save_mode', False):
                        if save_queue.full(): save_queue.get_nowait()
                        save_queue.put(sync_data, block=False)
                except Empty: continue
        except Exception as e:
            logger.exception(f"进程发生未捕获的异常: {e}")
        finally:
            logger.info("进程已结束。")

    @staticmethod
    def _data_record_process_worker(save_queue: Queue, stop_event: Event, camera_names: List[str], shared_state: DictProxy, video_fps: int) -> None:
        logger = logging.getLogger("RecordProcess")
        logger.info("进程已启动，等待保存指令。")
        
        zarr_root = None
        video_writers = {}
        data_buffer = []

        # 使用共享状态来传递动作
        shared_state['last_action'] = None

        while not stop_event.is_set():
            try:
                # 检查是否开始/停止保存
                if shared_state.get('save_mode', False) and zarr_root is None:
                    save_path = Path(shared_state['save_path'])
                    logger.info(f"开始新的录制会话，路径: {save_path}")
                    zarr_root = zarr.open(str(save_path / 'episode_data.zarr'), 'w')
                    # 初始化 Zarr 数组
                    zarr_root.create_dataset('timestamps', shape=(0,), chunks=(1,), dtype='f8')
                    zarr_root.create_dataset('joint_state', shape=(0, 7), chunks=(1, 7), dtype='f8')
                    zarr_root.create_dataset('action', shape=(0, 7), chunks=(1, 7), dtype='f8')

                    # 初始化视频写入器
                    for cam_name in camera_names:
                        video_path = str(save_path / f'{cam_name}.mp4')
                        video_writers[cam_name] = imageio.get_writer(video_path, fps=video_fps)
                    data_buffer = []

                elif not shared_state.get('save_mode', False) and zarr_root is not None:
                    logger.info("停止录制会话，正在清空缓冲区并关闭文件...")
                    if data_buffer:
                        timestamps = np.array([d['timestamp'] for d in data_buffer])
                        joint_states = np.array([d['arm_data']['joint_state'] for d in data_buffer])
                        actions = np.array([d['action'] for d in data_buffer])

                        zarr_root['timestamps'].append(timestamps)
                        zarr_root['joint_state'].append(joint_states)
                        zarr_root['action'].append(actions)

                    zarr_root = None
                    for writer in video_writers.values():
                        writer.close()
                    video_writers = {}
                    logger.info("文件已关闭。")

                # 处理数据队列
                if zarr_root is not None:
                    try:
                        sync_data = save_queue.get_nowait()
                        
                        action = shared_state.get('last_action')
                        if action is None:
                            action = np.zeros(7)
                        
                        sync_data['action'] = action
                        data_buffer.append(sync_data)
                        
                        for cam_name, image in sync_data['images'].items():
                            if cam_name in video_writers:
                                video_writers[cam_name].append_data(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                        
                        if len(data_buffer) >= 100:
                            timestamps = np.array([d['timestamp'] for d in data_buffer])
                            joint_states = np.array([d['arm_data']['joint_state'] for d in data_buffer])
                            actions = np.array([d['action'] for d in data_buffer])

                            zarr_root['timestamps'].append(timestamps)
                            zarr_root['joint_state'].append(joint_states)
                            zarr_root['action'].append(actions)
                            data_buffer = []

                    except Empty:
                        time.sleep(0.001)
            except Exception as e:
                logger.error(f"录制进程发生错误: {e}", exc_info=True)
                time.sleep(1)
        
        logger.info("录制进程已结束。")