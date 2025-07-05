#!/usr/bin/env python3
# coding=utf-8

"""
数据采集脚本 (按预设时长自动停止)

本脚本使用 ProcessManager 来协调多进程数据采集。
它允许用户预先定义要录制的轮数（episodes）和每一轮的固定时长。
程序将在达到指定时长后自动停止录制。
"""

import time
import logging
import sys
from pathlib import Path
import argparse
import datetime
import cv2


# 从另一个文件导入核心的 ProcessManager 类
try:
    from process_manager import ProcessManager
except ImportError:
    logging.critical("无法导入 ProcessManager。请确保 'process_manager.py' 文件在同一个目录下。")
    sys.exit(1)


def setup_logging():
    """配置日志格式和级别"""
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])


def get_user_input() -> (int, int):
    """ ### 添加：获取用户输入的轮数和时长 ### """
    while True:
        try:
            num_episodes_str = input("请输入要录制的总轮数 (例如: 5): ").strip()
            if not num_episodes_str:
                print("输入不能为空，请重新输入。")
                continue
            num_episodes = int(num_episodes_str)
            if num_episodes <= 0:
                print("轮数必须是正整数。")
                continue
            break
        except ValueError:
            print("无效的输入，请输入一个整数。")

    while True:
        try:
            duration_str = input("请输入每一轮的录制时长（秒）(例如: 10): ").strip()
            if not duration_str:
                print("输入不能为空，请重新输入。")
                continue
            duration = int(duration_str)
            if duration <= 0:
                print("时长必须是正整数。")
                continue
            return num_episodes, duration
        except ValueError:
            print("无效的输入，请输入一个整数。")


def main(args):
    """运行数据采集过程的主函数"""
    setup_logging()

    # --- 1. 初始化 ProcessManager ---
    manager = None
    try:
        logging.info(f"正在使用配置文件初始化 ProcessManager: {args.config}")
        manager = ProcessManager(main_config_path=args.config, mode="record")
    except ValueError as e:
        logging.critical(f"ProcessManager 初始化失败: {e}")
        sys.exit(1)
    except Exception as e:
        logging.critical(f"初始化过程中发生意外错误: {e}", exc_info=True)
        sys.exit(1)

    # --- 2. 启动所有后台进程 ---
    try:
        logging.info("正在启动所有数据采集和处理子进程...")
        if not manager.start_processes():
            logging.critical("启动子进程失败。程序退出。")
            return

        logging.info("所有进程已成功运行。")

        preview_camera_name = None
        if cv2 and manager.camera_configs:
            preview_camera_name = manager.camera_configs[0]['name']
            logging.info(f"将使用摄像头 '{preview_camera_name}' 进行实时预览。")
        else:
            logging.warning("未配置摄像头或 OpenCV 不可用。实时预览功能已禁用。")

        # --- 3. 获取用户设定并开始采集循环 --- ### 修改部分 ###
        num_episodes_to_run, episode_duration_sec = get_user_input()
        logging.info(f"配置完成：将录制 {num_episodes_to_run} 轮，每轮持续 {episode_duration_sec} 秒。")

        for episode_num in range(1, num_episodes_to_run + 1):
            print("\n" + "=" * 50)
            print(f"准备录制第 {episode_num} / {num_episodes_to_run} 轮...")
            print("请根据需要摆放好机器人和实验环境。")
            input("准备就绪后，按 ENTER 键开始本轮录制...")

            # --- 开始录制 ---
            episode_name = f"episode_{episode_num:03d}_{time.strftime('%Y%m%d_%H%M%S')}"
            save_path = args.output_dir / episode_name

            try:
                save_path.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                logging.error(f"无法创建保存目录 {save_path}: {e}")
                logging.info("跳过本轮...")
                continue

            manager.start_save(str(save_path))
            start_time = time.time()
            logging.info(f"第 {episode_num} 轮录制已开始。将持续 {episode_duration_sec} 秒。")
            logging.info(f"数据正在保存到: {save_path}")

            # --- 自动计时录制循环 --- ### 修改部分 ###
            while time.time() - start_time < episode_duration_sec:
                elapsed_time = time.time() - start_time
                remaining_time = episode_duration_sec - elapsed_time

                if preview_camera_name:
                    sync_data = manager.get_synchronized_data(timeout=0.1)
                    if sync_data and 'images' in sync_data:
                        image_to_show = sync_data['images'].get(preview_camera_name)
                        if image_to_show is not None:
                            # 在图像上绘制状态信息
                            elapsed_str = str(datetime.timedelta(seconds=int(elapsed_time)))
                            remaining_str = str(datetime.timedelta(seconds=int(remaining_time)))
                            text_to_display = f"REC ● {elapsed_str} / {str(datetime.timedelta(seconds=episode_duration_sec))}"

                            cv2.rectangle(image_to_show, (5, 5), (420, 35), (0, 0, 150), -1)
                            cv2.putText(image_to_show, text_to_display, (10, 27),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                            cv2.imshow(f"实时预览 - 第 {episode_num} 轮", image_to_show)

                    # 允许按 'q' 提前退出本轮录制
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logging.warning(f"用户提前中止了第 {episode_num} 轮录制。")
                        break
                else:
                    # 在控制台打印倒计时
                    sys.stdout.write(f"\r正在录制... 剩余时间: {int(remaining_time)} 秒")
                    sys.stdout.flush()
                    time.sleep(1)

            # --- 自动或手动停止录制 ---
            manager.stop_save()

            if preview_camera_name:
                cv2.destroyAllWindows()
            else:
                sys.stdout.write("\n")  # 换行

            actual_duration = time.time() - start_time
            logging.info(f"第 {episode_num} 轮录制已完成。")
            logging.info(f"实际录制时长: {actual_duration:.2f} 秒。")
            logging.info("等待 2 秒，以确保保存队列中的数据被完全处理...")
            time.sleep(2)

        logging.info("所有预设轮次的录制已全部完成！")

    except KeyboardInterrupt:
        logging.info("\n用户中断了程序 (Ctrl+C)。正在关闭...")
    except Exception as e:
        logging.critical(f"主循环中发生未处理的异常: {e}", exc_info=True)
    finally:
        if manager:
            logging.info("正在停止所有进程并断开设备连接...")
            manager.stop_processes()
            logging.info("关闭完成。程序退出。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="为机械臂和摄像头运行多进程数据采集程序 (按预设时长自动停止)。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '-c', '--config',
        type=str,
        default="process_manager_config.json",
        help="主进程管理器的 JSON 配置文件路径。"
    )
    parser.add_argument(
        '-o', '--output-dir',
        type=Path,
        default=Path("./collected_data"),
        help="用于保存数据片段的基础目录。"
    )

    parsed_args = parser.parse_args()
    parsed_args.output_dir.mkdir(parents=True, exist_ok=True)

    main(parsed_args)