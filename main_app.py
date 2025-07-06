#!/usr/bin/env python3
# coding=utf-8

"""
主应用程序 (main_app.py) - 交互式录制版 + 健康检查 + 实时预览
===========================================================
在每次录制开始前，提供一个实时视频预览，并等待用户按键确认。
"""

import sys
import time
import logging
import argparse
from pathlib import Path

from process_manager import ProcessManager

try:
    import cv2
except ImportError:
    cv2 = None
    logging.warning("OpenCV 未安装，实时图像显示功能将被禁用。")

# ... (logging 和 get_user_input 函数保持不变) ...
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

# ==========================================================
# --- 修改 run_episode 函数以包含预览循环 ---
# ==========================================================
def run_episode(manager: ProcessManager, episode_index: int, total_episodes: int, duration: int):
    """运行单次录制任务，并在开始前提供实时预览。"""
    logger = logging.getLogger("EpisodeRunner")

    if not manager.check_processes_health():
        raise RuntimeError("核心数据采集进程已终止。")

    logger.info("=" * 60)
    logger.info(f"准备开始第 {episode_index + 1} 组录制 (共 {total_episodes} 组)。")
    logger.info(f"本组录制时长: {duration} 秒。")

    save_directory = Path("recorded_data") / f"episode_{episode_index:03d}"
    save_directory.mkdir(parents=True, exist_ok=True)
    logger.info(f"数据将保存到: '{save_directory}'")

    # --- 预览和等待阶段 ---
    if cv2:
        print("实时预览已启动。请将焦点置于任意摄像头窗口上，然后按 's' 键开始录制，按 'q' 键退出整个程序。")
        while True:
            # 持续获取数据用于预览
            sync_data = manager.get_synchronized_data(timeout=0.1)
            if sync_data:
                for camera_name, image in sync_data['images'].items():
                    preview_text = "PREVIEW | Press 's' to start REC"
                    cv2.putText(image, preview_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow(camera_name, image)
            
            # 关键：持续调用 waitKey 来刷新窗口并捕获按键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                print("\n检测到 's' 键，准备开始录制...")
                break # 跳出预览循环，进入录制阶段
            if key == ord('q'):
                raise KeyboardInterrupt("用户在预览时按下了 'q'。")
    else:
        # 无头模式
        input("按 Enter 键开始录制...")

    # --- 倒计时和录制阶段 (与之前相同) ---
    for i in range(3, 0, -1):
        sys.stdout.write(f"\r倒计时开始... {i} ")
        sys.stdout.flush()
        time.sleep(1)
    sys.stdout.write("\r录制开始！" + " " * 20 + "\n")
    
    manager.start_save(str(save_directory))
    
    start_time = time.time()
    
    while time.time() - start_time < duration:
        sync_data = manager.get_synchronized_data(timeout=0.1)
        if sync_data:
            elapsed_time = time.time() - start_time
            remaining_time = duration - elapsed_time
            arm_pos = sync_data['arm_data']['joint_state']
            log_message = (
                f"录制中 [组 {episode_index + 1}/{total_episodes}] | "
                f"剩余时间: {remaining_time:.1f}s | "
                f"机械臂 J1: {arm_pos[0]:.4f}"
            )
            sys.stdout.write('\r' + log_message)
            sys.stdout.flush()

            if cv2:
                for camera_name, image in sync_data['images'].items():
                    status_text = f"REC | Episode {episode_index + 1} | {remaining_time:.1f}s left"
                    cv2.putText(image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imshow(camera_name, image)
                
                # 即使在录制中，也要调用 waitKey
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.warning("在录制过程中检测到 'q' 键，将中止所有操作。")
                    raise KeyboardInterrupt
    
    manager.stop_save()
    sys.stdout.write('\n')
    logger.info(f"第 {episode_index + 1} 组录制完成。")


# --- main 函数保持不变 ---
def main():
    logger = logging.getLogger("MainApp")

    parser = argparse.ArgumentParser(description="交互式机器人数据采集主程序")
    parser.add_argument("-n", "--num-episodes", type=int, help="要录制的数据集总组数 (episodes)")
    parser.add_argument("-t", "--duration", type=int, help="每一组录制的固定时长（秒）")
    args = parser.parse_args()

    num_episodes = args.num_episodes if args.num_episodes is not None else get_user_input("请输入要录制的数据集总组数: ", int)
    duration_per_episode = args.duration if args.duration is not None else get_user_input("请输入每一组录制的固定时长（秒）: ", int)

    logger.info(f"计划任务: 录制 {num_episodes} 组数据，每组 {duration_per_episode} 秒。")

    manager: ProcessManager | None = None
    try:
        logger.info("正在初始化 ProcessManager...")
        manager = ProcessManager(main_config_path="process_manager_config.json", mode="record")

        logger.info("正在启动所有后台进程...")
        if not manager.start_processes():
            logger.critical("启动后台进程失败，程序退出。")
            return

        logger.info("所有进程已成功启动。")
        
        logger.info("等待硬件初始化 (3秒)...")
        time.sleep(3)
        if not manager.check_processes_health():
            raise RuntimeError("硬件初始化失败，部分核心进程已退出。请检查硬件连接、电源和配置。")
        
        logger.info("健康检查通过，准备开始数据采集流程...")

        for i in range(num_episodes):
            run_episode(manager, episode_index=i, total_episodes=num_episodes, duration=duration_per_episode)
            if i < num_episodes - 1:
                logger.info("请准备下一组录制。")
        
        logger.info("=" * 60)
        logger.info("所有录制任务已全部完成！")

    except (KeyboardInterrupt, RuntimeError) as e:
        logger.info(f"\n程序中断或发生严重错误: {e}")
    except Exception as e:
        logger.critical(f"主应用发生未处理的异常: {e}", exc_info=True)
    finally:
        logger.info("正在关闭所有进程...")
        if manager:
            manager.stop_save()
            manager.stop_processes()
        if cv2:
            cv2.destroyAllWindows()
        logger.info("应用程序已干净地退出。")


if __name__ == '__main__':
    main()