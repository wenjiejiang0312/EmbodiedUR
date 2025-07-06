#!/usr/bin/env python3
# coding=utf-8

"""
主应用程序 (main_app.py) - 交互式录制版
========================================
支持通过命令行参数或交互式提示来设置录制流程。

功能:
1. 通过命令行参数 `-n` (组数) 和 `-t` (时长) 控制录制。
2. 如果未提供参数，则会交互式地询问用户。
3. 按顺序录制多组数据，每组之间有用户确认环节。
4. 实时显示数据流和录制状态。
5. 优雅地处理程序退出。
"""

import sys
import time
import logging
import argparse # 导入 argparse 用于处理命令行参数
from pathlib import Path

# 导入我们的核心模块
from process_manager import ProcessManager

# 尝试导入OpenCV用于显示
try:
    import cv2
except ImportError:
    cv2 = None
    logging.warning("OpenCV 未安装，实时图像显示功能将被禁用。")

# 配置主应用的日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])

def get_user_input(prompt: str, type_converter=int) -> any:
    """一个健壮的函数，用于从用户那里获取特定类型的输入。"""
    while True:
        try:
            value = type_converter(input(prompt))
            if value > 0:
                return value
            else:
                print("输入值必须大于0，请重试。")
        except ValueError:
            print(f"输入无效，请输入一个有效的{type_converter.__name__}。")

def run_episode(manager: ProcessManager, episode_index: int, total_episodes: int, duration: int):
    """运行单次录制任务（一个episode）"""
    logger = logging.getLogger("EpisodeRunner")
    logger.info("=" * 60)
    logger.info(f"准备开始第 {episode_index + 1} 组录制 (共 {total_episodes} 组)。")
    logger.info(f"本组录制时长: {duration} 秒。")

    # 创建本次录制的保存目录
    save_directory = Path("recorded_data") / f"episode_{episode_index:03d}"
    save_directory.mkdir(parents=True, exist_ok=True)
    logger.info(f"数据将保存到: '{save_directory}'")

    # 等待用户确认开始
    if cv2:
        print("请将焦点置于任意一个摄像头窗口上，然后按 's' 键开始录制...")
    else:
        input("按 Enter 键开始录制...")

    # 开始前的倒计时
    for i in range(3, 0, -1):
        sys.stdout.write(f"\r倒计时开始... {i} ")
        sys.stdout.flush()
        time.sleep(1)
    sys.stdout.write("\r录制开始！" + " " * 20 + "\n")
    
    # 命令 ProcessManager 开始保存
    manager.start_save(str(save_directory))
    
    start_time = time.time()
    is_running = True
    
    while is_running:
        now = time.time()
        elapsed_time = now - start_time
        
        if elapsed_time >= duration:
            is_running = False
            continue

        # 从 ProcessManager 获取最新一帧同步数据
        sync_data = manager.get_synchronized_data(timeout=0.1)

        if sync_data:
            # 实时显示和打印信息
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
                
                # 在录制过程中也可以按 'q' 提前中止整个程序
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.warning("在录制过程中检测到 'q' 键，将中止所有操作。")
                    raise KeyboardInterrupt
    
    # 停止保存
    manager.stop_save()
    sys.stdout.write('\n') # 换行
    logger.info(f"第 {episode_index + 1} 组录制完成。")


def main():
    """主函数"""
    logger = logging.getLogger("MainApp")

    # --- 1. 使用 argparse 解析命令行参数 ---
    parser = argparse.ArgumentParser(description="交互式机器人数据采集主程序")
    parser.add_argument("-n", "--num-episodes", type=int, help="要录制的数据集总组数 (episodes)")
    parser.add_argument("-t", "--duration", type=int, help="每一组录制的固定时长（秒）")
    args = parser.parse_args()

    # --- 2. 如果未提供命令行参数，则交互式地询问用户 ---
    if args.num_episodes is None:
        num_episodes = get_user_input("请输入要录制的数据集总组数: ", int)
    else:
        num_episodes = args.num_episodes

    if args.duration is None:
        duration_per_episode = get_user_input("请输入每一组录制的固定时长（秒）: ", int)
    else:
        duration_per_episode = args.duration

    logger.info(f"计划任务: 录制 {num_episodes} 组数据，每组 {duration_per_episode} 秒。")

    manager: ProcessManager | None = None
    try:
        # --- 3. 初始化并启动 ProcessManager ---
        logger.info("正在初始化 ProcessManager...")
        # 注意：这里我们使用 'record' 模式，因为主要目的是保存数据
        # 但 get_synchronized_data 仍然可以工作，用于实时反馈
        manager = ProcessManager(main_config_path="process_manager_config.json", mode="record")

        logger.info("正在启动所有后台进程...")
        if not manager.start_processes():
            logger.critical("启动后台进程失败，程序退出。")
            return

        logger.info("所有进程已成功启动。准备开始数据采集流程...")
        
        # --- 4. 按顺序执行每一组录制任务 ---
        for i in range(num_episodes):
            run_episode(manager, episode_index=i, total_episodes=num_episodes, duration=duration_per_episode)
            if i < num_episodes - 1:
                logger.info("请准备下一组录制。")
        
        logger.info("=" * 60)
        logger.info("所有录制任务已全部完成！")

    except KeyboardInterrupt:
        logger.info("\n用户请求中断 (Ctrl+C)。")
    except Exception as e:
        logger.critical(f"主应用发生未处理的异常: {e}", exc_info=True)
    finally:
        # --- 5. 确保在程序退出时，所有子进程都被干净地关闭 ---
        logger.info("正在关闭所有进程...")
        if manager:
            # 确保在退出前停止任何可能正在进行的录制
            manager.stop_save()
            manager.stop_processes()
        if cv2:
            cv2.destroyAllWindows()
        logger.info("应用程序已干净地退出。")


if __name__ == '__main__':
    main()