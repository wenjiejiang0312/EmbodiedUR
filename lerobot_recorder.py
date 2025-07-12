# lerobot_recorder.py (最终完整版 - 已修复死锁和多Episode录制问题)
import logging
import time
from queue import Empty
from multiprocessing import Queue, Event
from multiprocessing.managers import DictProxy
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from utils import transform_data_to_lerobot_frame

def lerobot_record_process_worker(
    save_queue: Queue,
    stop_event: Event,
    shared_state: DictProxy,
) -> None:
    logger = logging.getLogger("LeRobotRecordProcess")
    logger.info("进程已启动，等待指令。")
    
    dataset: LeRobotDataset | None = None
    frame_buffer = [] # <-- 我们需要这个内存缓冲区
    is_recording_active = False

    logger.info("等待主进程提供数据集配置...")
    while not stop_event.is_set():
        if shared_state.get('dataset_path') is not None:
            logger.info("收到数据集配置。")
            break
        time.sleep(0.5)

    if stop_event.is_set():
        logger.info("在初始化完成前收到停止信号，进程退出。")
        return

    try:
        dataset_path = Path(shared_state.get('dataset_path'))
        tolerance_s = shared_state.get('dataset_tolerance_s', 0.005)
        logger.info(f"使用时间戳容差: {tolerance_s} 秒")
        
        # 仅进行一次数据集的创建或加载
        if not dataset_path.exists():
            logger.info(f"数据集不存在，正在路径 '{dataset_path}' 创建。")
            dataset = LeRobotDataset.create(
                repo_id=dataset_path.name,
                root=dataset_path.parent,
                features=shared_state.get('dataset_features'),
                fps=shared_state.get('dataset_fps'),
                robot_type=shared_state.get('dataset_robot_type'),
                tolerance_s=tolerance_s
            )
        else:
            logger.info(f"加载已存在的数据集: '{dataset_path}'")
            dataset = LeRobotDataset(
                dataset_path, 
                download_videos=False,
                tolerance_s=tolerance_s
            )
        
        dataset.start_image_writer()

    except Exception as e:
        error_msg = f"数据集初始化失败: {e}"
        logger.critical(error_msg, exc_info=True)
        shared_state['recorder_error'] = error_msg
        return

    try:
        while not stop_event.is_set():
            # --- MODIFICATION START: 简化状态机逻辑 ---
            
            # 检查是否需要切换到录制状态
            if not is_recording_active and shared_state.get('episode_active', False):
                logger.info("检测到开始指令，清空缓冲区并开始缓存数据帧。")
                frame_buffer.clear()
                is_recording_active = True
                shared_state['saving_in_progress'] = True # 通知主进程我们开始忙碌

            # 检查是否需要切换到保存状态
            elif is_recording_active and not shared_state.get('episode_active', False):
                logger.info(f"检测到停止指令，收到 {len(frame_buffer)} 帧数据，开始保存。")
                is_recording_active = False # 停止接收新数据
                
                if not frame_buffer:
                    logger.warning("录制结束，但没有收集到任何数据，跳过保存。")
                    shared_state['saving_in_progress'] = False
                    continue

                # 清理 LeRobotDataset 内部的旧 episode buffer
                dataset.clear_episode_buffer()

                # 将缓存的数据帧添加到 dataset 中
                for frame_data in frame_buffer:
                    lerobot_frame = transform_data_to_lerobot_frame(frame_data['sync_data'], frame_data['action'])
                    dataset.add_frame(lerobot_frame, task="default_task", timestamp=frame_data['sync_data']['timestamp'])

                # 保存整个 episode
                dataset.save_episode()
                
                logger.info(f"Episode {dataset.num_episodes - 1} 已成功保存。")
                
                frame_buffer.clear()
                shared_state['saving_in_progress'] = False # 通知主进程保存完成

            # 如果正在录制，从队列中获取数据并存入内存缓冲区
            if is_recording_active:
                try:
                    # 使用非阻塞的 get，避免卡住
                    sync_data = save_queue.get_nowait() 
                    action = shared_state.get('last_action')
                    if action is None:
                        continue # 如果 action 还没准备好，跳过这一帧
                    
                    frame_buffer.append({'sync_data': sync_data, 'action': np.array(action)})
                except Empty:
                    # 队列为空是正常现象，短暂休眠避免CPU空转
                    time.sleep(0.005) 
            else:
                # 如果不在录制也不在保存，就休息一下
                time.sleep(0.1)
            
            # --- MODIFICATION END ---

    except (KeyboardInterrupt, SystemExit):
        logger.info("录制进程收到退出信号。")
    except Exception as e:
        error_msg = f"录制进程发生致命错误: {e}"
        logger.critical(error_msg, exc_info=True)
        shared_state['recorder_error'] = error_msg
    finally:
        if dataset and dataset.image_writer:
            dataset.stop_image_writer()
        shared_state['saving_in_progress'] = False
        logger.info("进程已结束。")
