# lerobot_recorder.py (最终完整版 - 离线保存模式)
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

    frame_buffer = []
    is_recording_active = False

    try:
        while not stop_event.is_set():
            is_episode_active_from_main = shared_state.get('episode_active', False)

            # 状态转换：开始录制
            if is_episode_active_from_main and not is_recording_active:
                logger.info("检测到开始指令，清空缓冲区并开始缓存数据帧。")
                frame_buffer.clear()
                is_recording_active = True
                shared_state['saving_in_progress'] = True # 立即通知主进程“正在处理中”

            # 如果正在录制，则将数据帧缓存到内存
            if is_recording_active:
                try:
                    sync_data = save_queue.get(timeout=0.1)
                    action = shared_state.get('last_action')
                    if action is None:
                        continue
                    
                    frame_buffer.append({'sync_data': sync_data, 'action': np.array(action)})
                except Empty:
                    # 如果主进程发了停止信号，但队列中还有数据，继续处理
                    if not is_episode_active_from_main:
                        pass
                    else:
                        continue
            
            # 状态转换：结束录制
            if not is_episode_active_from_main and is_recording_active:
                is_recording_active = False # 停止接收新数据
                logger.info(f"检测到停止指令，收到 {len(frame_buffer)} 帧数据，开始保存。")
                
                if not frame_buffer:
                    logger.warning("录制结束，但没有收集到任何数据，跳过保存。")
                    shared_state['saving_in_progress'] = False
                    continue

                dataset_path = Path(shared_state.get('dataset_path'))
                TOLERANCE_S = 0.005
                # 如果是第一次，则创建数据集；否则加载它
                if not dataset_path.exists():
                    logger.info(f"数据集不存在，正在路径 '{dataset_path}' 创建。")
                    dataset = LeRobotDataset.create(
                        repo_id=dataset_path.name,
                        root=dataset_path.parent,
                        features=shared_state.get('dataset_features'),
                        fps=shared_state.get('dataset_fps'),
                        robot_type=shared_state.get('dataset_robot_type'),
                    )
                else:
                    logger.info(f"加载已存在的数据集: '{dataset_path}'")
                    dataset = LeRobotDataset(dataset_path, download_videos=False)

                # 启动图像写入器
                dataset.start_image_writer()
                
                # 将缓存的数据帧转换为 lerobot 格式并添加
                for frame_data in frame_buffer:
                    lerobot_frame = transform_data_to_lerobot_frame(frame_data['sync_data'], frame_data['action'])
                    dataset.add_frame(lerobot_frame, task="default_task", timestamp=frame_data['sync_data']['timestamp'])

                # 保存整个 episode
                dataset.save_episode()
                
                logger.info(f"Episode {dataset.num_episodes - 1} 已成功保存。")
                
                frame_buffer.clear()
                shared_state['saving_in_progress'] = False # 通知主进程保存完成

            # 如果无事可做，短暂休眠
            if not is_recording_active:
                time.sleep(0.1)

    except (KeyboardInterrupt, SystemExit):
        logger.info("录制进程收到退出信号。")
    except Exception as e:
        error_msg = f"录制进程发生致命错误: {e}"
        logger.critical(error_msg, exc_info=True)
        shared_state['recorder_error'] = error_msg
    finally:
        shared_state['saving_in_progress'] = False
        logger.info("进程已结束。")
