# main_app.py (最终完整版 - 离线保存模式 - 已应用方案一修复)
import sys
import time
import logging
import argparse
import shutil
from pathlib import Path

from process_manager import ProcessManager
from gello_control import GelloController
# 注意：主进程不再需要直接导入 LeRobotDataset
from utils import build_lerobot_features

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
DEFAULT_DATASET_NAME = "my-ur5-gello-dataset"
ACTION_DIM = 7
STATE_DIM = 7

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

def run_episode(manager: ProcessManager, gello_controller: GelloController, episode_index: int, total_episodes: int, duration: int):
    logger = logging.getLogger("EpisodeRunner")
    
    if manager.shared_state.get('saving_in_progress'):
        logger.warning("检测到上一次保存仍在进行中，等待其完成...")
        while manager.shared_state.get('saving_in_progress'):
            time.sleep(0.5)
            if manager.shared_state.get('recorder_error'):
                raise RuntimeError(f"录制进程在等待时报告错误: {manager.shared_state['recorder_error']}")

    if manager.shared_state.get('recorder_error'):
        raise RuntimeError(f"录制进程报告了一个持续存在的错误: {manager.shared_state['recorder_error']}")

    if not manager.check_processes_health():
        raise RuntimeError("核心数据采集进程已终止。")

    logger.info("=" * 60)
    logger.info(f"准备开始第 {episode_index + 1} 组录制 (共 {total_episodes} 组)。")
    logger.info(f"本组录制时长: {duration} 秒。")

    print("\n实时预览已启动。请操纵Gello将机器人移动到起始位置。")
    print("将焦点置于任意摄像头窗口上，然后按 's' 键开始录制，按 'q' 键退出整个程序。")
    while True:
        obs = manager.get_synchronized_data(timeout=0.1)
        if not obs: continue
        
        action = gello_controller.get_action(obs['arm_data'])
        if action is not None:
            manager.send_action(action)
            manager.shared_state['last_action'] = action.tolist()

        if cv2:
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
            if input("无头模式：按 Enter 键开始录制，或输入 'q' 退出...") == 'q':
                 raise KeyboardInterrupt("用户在无头模式下选择退出。")
            break

    for i in range(3, 0, -1):
        sys.stdout.write(f"\r倒计时开始... {i} ")
        sys.stdout.flush()
        time.sleep(1)
    sys.stdout.write("\r录制开始！" + " " * 20 + "\n")
    
    manager.start_episode()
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

    manager.stop_episode()
    sys.stdout.write('\n')
    logger.info(f"第 {episode_index + 1} 组录制完成。")
    
    logger.info(f"正在为第 {episode_index + 1} 组数据进行文件保存，请稍候...")
    wait_start_time = time.time()
    while manager.shared_state.get('saving_in_progress', True):
        elapsed = time.time() - wait_start_time
        sys.stdout.write(f"\r保存中... (已用时: {elapsed:.1f}s)")
        sys.stdout.flush()
        time.sleep(0.2)
        
        if manager.shared_state.get('recorder_error'):
            raise RuntimeError(f"录制进程在保存时报告错误: {manager.shared_state['recorder_error']}")
        
        if elapsed > 300: # 5分钟超时
            raise RuntimeError("保存数据超时！录制进程可能已卡住。")

    sys.stdout.write('\n')
    logger.info(f"第 {episode_index + 1} 组数据保存完成。")

def main():
    logger = logging.getLogger("MainApp")

    parser = argparse.ArgumentParser(description="Gello遥操作数据采集主程序 (本地存储版)")
    parser.add_argument("-n", "--num-episodes", type=int, help="要录制的数据集总组数 (episodes)")
    parser.add_argument("-t", "--duration", type=int, help="每一组录制的固定时长（秒）")
    parser.add_argument("--name", type=str, default=DEFAULT_DATASET_NAME, help="本地数据集的名称 (将作为目录名)")
    parser.add_argument("--root", type=str, default="recorded_data", help="存储所有数据集的根目录")
    args = parser.parse_args()

    num_episodes = args.num_episodes if args.num_episodes is not None else get_user_input("请输入要录制的数据集总组数: ", int)
    duration_per_episode = args.duration if args.duration is not None else get_user_input("请输入每一组录制的固定时长（秒）: ", int)

    dataset_full_path = Path(args.root).resolve() / args.name
    
    logger.info(f"计划任务: 录制 {num_episodes} 组数据，每组 {duration_per_episode} 秒。")
    logger.info(f"数据将保存在: '{dataset_full_path}'")

    manager: ProcessManager | None = None
    gello_controller: GelloController | None = None
    
    try:
        logger.info("正在初始化 ProcessManager...")
        manager = ProcessManager(main_config_path=PROCESS_MANAGER_CONFIG, mode="record")

        manager.shared_state['saving_in_progress'] = False
        manager.shared_state['recorder_error'] = None
        
        logger.info("准备数据集配置...")
        camera_names = [cam['name'] for cam in manager.camera_configs]
        features = build_lerobot_features(
            camera_names=camera_names,
            action_dim=ACTION_DIM,
            state_dim=STATE_DIM,
            use_videos=True
        )

        # 仅在第一次启动时清理旧目录
        if num_episodes > 0:
            if dataset_full_path.exists():
                logger.warning(f"数据集目录 '{dataset_full_path}' 已存在，将删除以开始新的录制。")
                shutil.rmtree(dataset_full_path)
        
        # 将所有创建数据集所需的信息放入共享状态
        manager.shared_state['dataset_path'] = str(dataset_full_path)
        manager.shared_state['dataset_features'] = features
        manager.shared_state['dataset_fps'] = manager.video_fps
        manager.shared_state['dataset_robot_type'] = "UR5+Robotiq+Gello"
        
        # --- MODIFICATION START ---
        # 设置一个更合理的容差值，并将其传递给录制进程
        # 0.005 秒 (5毫秒) 是一个对真实硬件系统比较友好的值
        manager.shared_state['dataset_tolerance_s'] = 0.005
        # --- MODIFICATION END ---
        
        logger.info(f"数据集配置已传递给录制进程。")
        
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
            time.sleep(0.2)
        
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
            run_episode(manager, gello_controller, i, num_episodes, duration_per_episode)
        
        logger.info("=" * 60)
        logger.info("所有录制任务已全部完成！")

    except (KeyboardInterrupt, RuntimeError) as e:
        logger.warning(f"\n程序中断或发生严重错误: {e}")
    except Exception as e:
        logger.critical(f"主应用发生未处理的异常: {e}", exc_info=True)
    finally:
        logger.info("正在关闭所有设备和进程...")
        if manager:
            manager.stop_episode()
            manager.stop_processes()
        if gello_controller:
            gello_controller.disconnect()
        if cv2:
            cv2.destroyAllWindows()
        logger.info("应用程序已干净地退出。")

if __name__ == '__main__':
    main()