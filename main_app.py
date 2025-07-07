# main_app.py

#!/usr/bin/env python3
# coding=utf-8

import sys
import time
import logging
import argparse
from pathlib import Path

from process_manager import ProcessManager
from gello_control import GelloController

try:
    import cv2
except ImportError:
    cv2 = None
    logging.warning("OpenCV 未安装，实时图像显示功能将被禁用。")
try:
    import numpy as np
except ImportError:
    np = None
    logging.critical("Numpy 未安装，程序无法运行。")
    sys.exit(1)

GELLO_PORT = "/dev/ttyUSB0"
PROCESS_MANAGER_CONFIG = "process_manager_config.json"

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])

def get_user_input(prompt: str, type_converter=int) -> any:
    while True:
        try:
            value = type_converter(input(prompt))
            if value > 0: return value
            print("输入值必须大于0，请重试。")
        except ValueError:
            print(f"输入无效，请输入一个有效的{type_converter.__name__}。")

def run_episode(manager: ProcessManager, episode_index: int, total_episodes: int, duration: int, gello_controller: GelloController):
    logger = logging.getLogger("EpisodeRunner")

    if not manager.check_processes_health():
        raise RuntimeError("核心数据采集进程已终止。")

    logger.info("=" * 60)
    logger.info(f"准备开始第 {episode_index + 1} 组录制 (共 {total_episodes} 组)。")
    logger.info(f"本组录制时长: {duration} 秒。")

    save_directory = Path("recorded_data") / f"episode_{episode_index:03d}"
    save_directory.mkdir(parents=True, exist_ok=True)
    logger.info(f"数据将保存到: '{save_directory}'")

    if cv2:
        print("\n实时预览已启动。请操纵Gello将机器人移动到起始位置。")
        print("将焦点置于任意摄像头窗口上，然后按 's' 键开始录制，按 'q' 键退出整个程序。")
        while True:
            obs = manager.get_synchronized_data(timeout=0.1)
            if not obs: continue
            
            action = gello_controller.get_action(obs['arm_data'])
            if action is not None:
                manager.send_action(action)
                manager.shared_state['last_action'] = action.tolist()

            for camera_name, image in obs['images'].items():
                preview_text = "PREVIEW | Press 's' to start REC"
                cv2.putText(image, preview_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow(camera_name, image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                print("\n检测到 's' 键，准备开始录制...")
                break
            if key == ord('q'):
                raise KeyboardInterrupt("用户在预览时按下了 'q'。")
    else:
        input("无头模式：按 Enter 键开始录制...")

    for i in range(3, 0, -1):
        sys.stdout.write(f"\r倒计时开始... {i} ")
        sys.stdout.flush()
        time.sleep(1)
    sys.stdout.write("\r录制开始！" + " " * 20 + "\n")
    
    manager.start_save(str(save_directory))
    
    start_time = time.time()
    
    while time.time() - start_time < duration:
        obs = manager.get_synchronized_data(timeout=0.1)
        if not obs: continue

        action = gello_controller.get_action(obs['arm_data'])
        if action is None:
            logger.warning("无法从Gello获取动作，跳过此帧。")
            continue

        manager.send_action(action)
        manager.shared_state['last_action'] = action.tolist()
        
        elapsed_time = time.time() - start_time
        remaining_time = duration - elapsed_time
        arm_pos = obs['arm_data']['joint_state']
        log_message = (
            f"录制中 [组 {episode_index + 1}/{total_episodes}] | "
            f"剩余时间: {remaining_time:.1f}s | "
            f"机械臂 J1: {arm_pos[0]:.4f}"
        )
        sys.stdout.write('\r' + log_message)
        sys.stdout.flush()

        if cv2:
            for camera_name, image in obs['images'].items():
                status_text = f"REC | Episode {episode_index + 1} | {remaining_time:.1f}s left"
                cv2.putText(image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow(camera_name, image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt
    
    manager.stop_save()
    sys.stdout.write('\n')
    logger.info(f"第 {episode_index + 1} 组录制完成。")


def main():
    logger = logging.getLogger("MainApp")

    parser = argparse.ArgumentParser(description="Gello遥操作数据采集主程序")
    parser.add_argument("-n", "--num-episodes", type=int, help="要录制的数据集总组数 (episodes)")
    parser.add_argument("-t", "--duration", type=int, help="每一组录制的固定时长（秒）")
    args = parser.parse_args()

    num_episodes = args.num_episodes if args.num_episodes is not None else get_user_input("请输入要录制的数据集总组数: ", int)
    duration_per_episode = args.duration if args.duration is not None else get_user_input("请输入每一组录制的固定时长（秒）: ", int)

    logger.info(f"计划任务: 录制 {num_episodes} 组数据，每组 {duration_per_episode} 秒。")

    manager: ProcessManager | None = None
    gello_controller: GelloController | None = None
    try:
        logger.info("正在初始化 ProcessManager...")
        manager = ProcessManager(main_config_path=PROCESS_MANAGER_CONFIG, mode="record")

        logger.info("正在启动所有后台进程...")
        if not manager.start_processes():
            raise RuntimeError("启动后台进程失败，程序退出。")
        logger.info("所有进程已成功启动。等待硬件初始化 (5秒)...")
        time.sleep(5)
        if not manager.check_processes_health():
            raise RuntimeError("硬件初始化失败，部分核心进程已退出。")
        
        logger.info("获取机器人初始关节状态...")
        initial_obs = None
        for _ in range(10):
            initial_obs = manager.get_synchronized_data(timeout=0.5)
            if initial_obs: break
            logger.info("等待初始数据包...")
        
        if not initial_obs:
            raise RuntimeError("在超时时间内未能从后台进程获取到初始机器人状态。")
        
        initial_joints = initial_obs['arm_data'].get('joint_state')
        if initial_joints is None or len(initial_joints) < 6:
             raise RuntimeError(f"无法获取有效的初始关节状态。收到: {initial_joints}")

        logger.info("正在初始化 GelloController...")
        gello_controller = GelloController(port=GELLO_PORT, start_joints=initial_joints)
        if not gello_controller.connect():
            raise RuntimeError("无法连接到Gello设备。")
        
        logger.info("健康检查通过，准备开始数据采集流程...")

        for i in range(num_episodes):
            run_episode(manager, i, num_episodes, duration_per_episode, gello_controller)
        
        logger.info("=" * 60)
        logger.info("所有录制任务已全部完成！")

    except (KeyboardInterrupt, RuntimeError) as e:
        logger.warning(f"\n程序中断或发生严重错误: {e}")
    except Exception as e:
        logger.critical(f"主应用发生未处理的异常: {e}", exc_info=True)
    finally:
        logger.info("正在关闭所有设备和进程...")
        if manager:
            manager.stop_save()
            if 'last_action' in manager.shared_state:
                manager.shared_state['last_action'] = None
            manager.stop_processes()
        if gello_controller:
            gello_controller.disconnect()
        if cv2:
            cv2.destroyAllWindows()
        logger.info("应用程序已干净地退出。")


if __name__ == '__main__':
    main()