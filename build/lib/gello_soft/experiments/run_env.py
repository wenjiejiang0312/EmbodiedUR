import datetime
import time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from gello.agents.agent import BimanualAgent, DummyAgent
from gello.agents.gello_agent import GelloAgent
from gello.data_utils.format_obs import save_frame
from gello.env import RobotEnv
from gello.robots.robot import PrintRobot
from gello.zmq_core.robot_node import ZMQClientRobot


# --- 可配置区域 ---
# 如果未来需要更改，请直接修改下面的值
# --------------------
# 代理和机器人配置
AGENT_TYPE = "gello"
ROBOT_PORT = 6001
GELLO_PORT = "/dev/ttyUSB0"  # Gello 控制器的串口
HOSTNAME = "127.0.0.1"

# 机器人行为配置
CONTROL_HZ = 100
IS_BIMANUAL = False  # false, 因为是为单个UR5服务

# UR5的初始关节角度 (单位: 弧度).
# 这个角度 [0, -90, 0, -90, 0, 0] 是一个常见的 "竖直" 姿态.
START_JOINTS = np.deg2rad([0, -90, 0, -90, 0, 0])

# 数据收集配置 (如果使用)
USE_SAVE_INTERFACE = False # 如果需要键盘控制录制数据，请改为 True
DATA_DIR = "~/bc_data"  # 数据保存目录

# 其他
MOCK_ROBOT = False # 如果不连接真实机器人进行调试，请改为 True
VERBOSE = False
# --- 配置结束 ---


def print_color(*args, color=None, attrs=(), **kwargs):
    """用颜色打印文本到终端"""
    try:
        import termcolor
        if len(args) > 0:
            args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
        print(*args, **kwargs)
    except ImportError:
        print(*args, **kwargs) # 如果没有termcolor库，则正常打印


def main():
    """主执行函数，现在直接使用上面定义的配置"""
    
    print("--- 专用UR5-Gello控制程序 ---")

    if MOCK_ROBOT:
        robot_client = PrintRobot(8, dont_print=True)
        camera_clients = {}
    else:
        camera_clients = {}
        print(f"正在连接机器人服务器，地址: {HOSTNAME}:{ROBOT_PORT}...")
        robot_client = ZMQClientRobot(port=ROBOT_PORT, host=HOSTNAME)
    
    env = RobotEnv(robot_client, control_rate_hz=CONTROL_HZ, camera_dict=camera_clients)

    # --- 初始化 Gello Agent ---
    if AGENT_TYPE != "gello" or IS_BIMANUAL:
         raise ValueError("此脚本被配置为仅使用单个Gello Agent。请检查配置。")

    print(f"正在初始化Gello Agent，端口: {GELLO_PORT}...")
    agent = GelloAgent(port=GELLO_PORT, start_joints=START_JOINTS)
    
    # --- 移动到初始位置 ---
    if START_JOINTS is not None:
        print(f"正在移动到初始关节位置: {np.rad2deg(START_JOINTS).round(1)}")
        curr_joints = env.get_obs()["joint_positions"]
        
        # 检查机器人是否为6自由度（典型的UR5）
        if len(curr_joints) != len(START_JOINTS):
            print_color(f"警告: 机器人的自由度({len(curr_joints)})与配置的初始角度({len(START_JOINTS)})不匹配！", color="yellow")
        else:
            max_delta = (np.abs(curr_joints - START_JOINTS)).max()
            steps = min(int(max_delta / 0.01), 100) # 步长0.01 rad，最多100步
            
            if steps > 0:
                for jnt in np.linspace(curr_joints, START_JOINTS, steps):
                    env.step(jnt)
                    time.sleep(0.01) # 短暂休眠以确保平滑运动
        print("已到达初始位置。")

    
    # --- 安全检查和启动前的准备 ---
    print("准备启动，进行安全检查...")
    obs = env.get_obs()
    start_pos = agent.act(obs)
    joints = obs["joint_positions"]
    
    if len(start_pos) != len(joints):
        print_color(f"错误: Agent输出维度({len(start_pos)})与环境维度({len(joints)})不匹配！", color="red")
        return
    
    # 平滑过渡到Gello控制
    max_delta_step = 0.05
    for _ in range(25):
        obs = env.get_obs()
        command_joints = agent.act(obs)
        current_joints = obs["joint_positions"]
        delta = command_joints - current_joints
        max_joint_delta = np.abs(delta).max()
        if max_joint_delta > max_delta_step:
            delta = delta / max_joint_delta * max_delta_step
        env.step(current_joints + delta)
        time.sleep(1 / CONTROL_HZ)

    # 检查初始动作是否过大
    obs = env.get_obs()
    action = agent.act(obs)
    if np.any(np.abs(action - obs["joint_positions"]) > 0.5):
        print_color("警告: Gello Agent初始动作幅度过大，请检查Gello设备是否在合理位置。", color="yellow")


    if USE_SAVE_INTERFACE:
        from gello.data_utils.keyboard_interface import KBReset
        kb_interface = KBReset()
        print_color("键盘录制接口已启用。按's'开始录制，'d'停止录制。", color="cyan")


    print_color("\n控制已启动 🚀🚀🚀", color="green", attrs=("bold",))

    save_path = None
    start_time = time.time()
    
    try:
        while True:
            # 打印运行时间
            elapsed_time = time.time() - start_time
            message = f"\r运行时间: {round(elapsed_time, 2):.2f}s"
            print_color(message, color="white", end="", flush=True)
            
            obs = env.get_obs()
            action = agent.act(obs)
            
            # 如果启用了保存接口
            if USE_SAVE_INTERFACE:
                state = kb_interface.update()
                if state == "start":
                    dt_time = datetime.datetime.now()
                    save_path = (
                        Path(DATA_DIR).expanduser()
                        / AGENT_TYPE
                        / dt_time.strftime("%m%d_%H%M%S")
                    )
                    save_path.mkdir(parents=True, exist_ok=True)
                    print_color(f"\n开始录制数据到: {save_path}", color="blue")
                elif state == "save" and save_path is not None:
                    # 只有在录制状态下才保存
                    save_frame(save_path, datetime.datetime.now(), obs, action)
                elif state == "normal" and save_path is not None:
                    # 从录制状态变回普通状态
                    print_color(f"\n停止录制。", color="blue")
                    save_path = None

            env.step(action)
    except KeyboardInterrupt:
        print_color("\n程序被用户中断。正在安全退出...", color="yellow")
    finally:
        # 在退出前可以执行一些清理操作，例如让机器人回到一个安全位置
        print("\n程序结束。")


if __name__ == "__main__":
    main()