# EmbodiedUR: UR5 具身智能数据采集系统

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## 📖 项目简介

**EmbodiedUR** 是一个用于 UR5 机械臂的具身智能数据采集系统，支持多路 RGB(D) 图像、机器人关节状态、夹爪姿态等多模态信息的同步采集，专为模仿学习与行为建模任务而设计。

本系统采用模块化和多进程架构，旨在实现高频、稳定、无阻塞的数据流。它深度集成了 Gello 遥操作设备，并能直接生成与 [LeRobot](https://github.com/huggingface/lerobot) 框架兼容的 `Hugging Face` 数据集格式，极大地简化了从数据采集到模型训练的完整工作流。

## ✨ 核心特性

- **动态多进程架构**：`ProcessManager` 能够根据配置文件动态启动和管理所有硬件与数据处理进程，包括任意数量的相机进程，确保系统的高内聚和低耦合。
- **高频同步采集**：内置基于时间戳的同步服务 (`_sync_process_worker`)，能够精确对齐来自不同硬件源（相机、机械臂）的数据流，保证数据帧的一致性。
- **Gello 遥操作**：深度集成 Gello 遥操作设备，提供直观、低延迟的“所见即所得”示教体验。
- **LeRobot 格式原生支持**：`lerobot_recorder.py` 进程采用“先缓存后写入”的策略，将采集的数据流高效地写入 `zarr` 文件，生成符合 LeRobot 标准的本地数据集，无需二次转换。
- **双模式运行**：
    1.  **完整数据采集模式 (`main_app.py`)**：用于录制完整的、带有元数据的情节（episode）。
    2.  **纯遥操作模式 (`simple_teleop.py`)**：一个轻量级脚本，用于快速测试硬件连接和进行实时遥操作，无需启动录制流程。
- **健壮性设计**：进程间通信采用非阻塞队列，并有溢出保护机制，防止因数据处理延迟导致硬件采集进程阻塞。详细的日志系统便于调试和监控。
- **配置工具**：提供 `check_realsense.py` 脚本，方便用户快速获取相机序列号，简化配置过程。

## ⚙️ 架构概览

系统由 `ProcessManager` 统一管理，其核心数据流如下：

1.  **数据采集层 (生产者进程)**:
    *   **相机进程 (`_camera_process_worker`)**: 为 `camera_config.json` 中配置的每个摄像头启动一个独立进程。每个进程负责连接硬件、捕获图像，并将带时间戳的图像数据包（`DataPacket`）放入各自的摄像头队列中。
    *   **机械臂进程 (`_arm_process_worker`)**: 一个独立的进程，负责连接 `UR5` 和 `Robotiq` 夹爪。它循环读取机器人状态并执行从主进程接收到的动作指令，同时将带时间戳的状态数据包放入机械臂队列。

2.  **数据处理层 (中间进程)**:
    *   **同步进程 (`_sync_process_worker`)**: 这是数据对齐的核心。它不断地从所有硬件队列中拉取数据，并维护一个时间窗口缓冲区。通过一个基于参考相机时间戳的匹配算法，它能找到在时间上最接近的一组多模态数据（所有相机的图像 + 机械臂状态），并将它们组合成一个同步帧，放入**同步队列 (`sync_queue`)**。
    *   **数据路由进程 (`_data_router_process_worker`)**: 充当数据流的“交换机”。它从同步队列中取出同步好的数据帧，然后根据当前系统状态进行分发：
        - 无条件地发送一份到**显示队列 (`display_queue`)**，供主进程实时预览。
        - 如果 `episode_active` 状态为 `True`（即正在录制），则再复制一份发送到**保存队列 (`save_queue`)**。

3.  **应用与存储层**:
    *   **主进程 (`main_app.py`)**: 从显示队列获取数据用于 `cv2` 窗口预览。它处理用户输入（如按键），与 Gello 通信生成动作，并将动作指令发送给机械臂进程。它还通过共享状态字典 (`shared_state`) 控制录制的启停。
    *   **录制器进程 (`lerobot_record_process_worker`)**: 这是一个纯粹的消费者进程，它从保存队列中读取数据。采用“先缓存后写入”策略，在 `episode` 结束时将整个 `episode` 原子化地保存为 `LeRobot` 格式。

## 🛠️ 硬件要求

- **机械臂**: Universal Robots UR5/UR5e
- **夹爪**: Robotiq 2F-85/2F-140 (需启用 Modbus TCP/IP)
- **遥操作设备**: Gello 示教器
- **摄像头**: Intel RealSense D400 系列 (如 D435i) 或标准 USB 摄像头。
- **主机**: 一台运行 Linux (推荐) 或 Windows 的 PC，具有足够的 USB 端口和计算能力。

## 🚀 安装与环境配置

1.  **克隆仓库**
    ```bash
    git clone <your-repository-url>
    cd EmbodiedUR
    ```

2.  **创建并激活虚拟环境** (推荐)
    ```bash
    python -m venv venv
    source venv/bin/activate  # on Linux/macOS
    # venv\Scripts\activate  # on Windows
    ```

3.  **安装依赖**
    根据项目需求，创建一个 `requirements.txt` 文件，内容如下：
    ```text
    # requirements.txt
    numpy
    opencv-python
    ur-rtde
    robotiq-gripper
    pyserial
    huggingface-hub
    lerobot
    pyrealsense2
    # Gello 库的安装方式 (根据其发布方式)
    # 例如: pip install path/to/gello/library
    ```
    然后运行：
    ```bash
    pip install -r requirements.txt
    ```

## 📝 配置说明

在运行程序之前，请务必检查并修改以下 JSON 配置文件。

### 1. 配置相机 (`camera_config.json`)

此文件定义了所有要使用的摄像头。

- **获取相机信息**:
    - **对于 Intel RealSense 相机**: 运行 `check_realsense.py` 脚本来查找所有已连接的 RealSense 相机并获取它们的**序列号**。
      ```bash
      python check_realsense.py
      ```

- **编辑 `camera_config.json`**:
  这是一个配置了单个 RealSense D435i 相机的示例。

  ```json
  [
      {
          "name": "head_realsenseD435I",
          "type": "realsense",
          "camera_id": "334622072959",  // <-- 请替换为您通过 check_realsense.py 获取的序列号
          "width": 640,
          "height": 480,
          "fps": 30
      }
  ]
  ```

### 2. 配置机器人 (`ur_gripper_config.json`)

此文件定义了 UR5 机械臂和 Robotiq 夹爪的网络地址。

```json
{
    "ur5_ip": "192.168.1.198",      // <-- 请替换为您的 UR5 机械臂的实际 IP 地址
    "gripper_ip": "192.168.1.198",  // Robotiq 夹爪的 IP (通常与机械臂相同)
    "gripper_port": 63352           // Robotiq 夹爪的 Modbus 端口 (默认为 63352)
}
```

### 3. 主配置 (`process_manager_config.json`)

此文件是整个系统的入口配置，它指向其他具体的配置文件。通常只需确认路径正确即可。

```json
{
    "ur_gripper_config_file": "ur_gripper_config.json",
    "camera_config_file": "camera_config.json",
    "arm_name": "UR5_Gripper",
    "debug_mode": false
    // 注意: 如果您的 main_app.py 和 process_manager.py 使用了 video_fps，您可能需要在此添加 "video_fps": 30
}
```

## 🕹️ 使用指南

请确保所有硬件已正确连接并上电。

### 模式一：完整数据采集 (`main_app.py`)

此模式用于录制一个或多个 episode，并将其保存为 LeRobot 数据集。

1.  **启动采集程序**：
    ```bash
    python main_app.py --name my-first-dataset --num-episodes 5 --duration 30
    ```
    - `--name`: 数据集的名称，将作为保存在 `recorded_data` 目录下的文件夹名。
    - `--num-episodes`: 要录制的总 episode 数量。
    - `--duration`: 每个 episode 的录制时长（秒）。
    - 如果不提供参数，程序将以交互方式询问您输入这些值。

2.  **操作流程**：
    - 程序启动后，摄像头预览窗口会打开。
    - 使用 Gello 将机器人移动到您期望的起始位置。
    - 聚焦于任意一个摄像头窗口，按下 `s` 键开始倒计时并录制。
    - 录制结束后，程序会自动保存数据，并准备下一次录制。
    - 在任何时候，按下 `q` 键可以退出程序。

### 模式二：纯遥操作 (`simple_teleop.py`)

此模式用于快速测试机器人和 Gello 的控制，不会录制任何数据。

1.  **启动遥操作程序**：
    ```bash
    python simple_teleop.py --gello-port /dev/ttyUSB0
    ```
    - `--gello-port`: Gello 设备连接的串口。在 Linux 上通常是 `/dev/ttyUSB0` 或 `/dev/ttyACM0`，在 Windows 上是 `COM3` 等。
    - `--config`: 可以指定机器人配置文件的路径，默认为 `ur_gripper_config.json`。

2.  **操作流程**：
    - 程序启动并成功连接到机器人和 Gello 后，您可以立即开始遥操作。
    - 按 `Ctrl+C` 即可安全退出程序。

## 📂 项目结构解析

```
.
├── gello/                # Gello 库相关代码
├── lerobot/              # LeRobot 库相关代码 (或子模块)
├── main_app.py           # 完整数据采集模式的主入口
├── simple_teleop.py      # 纯遥操作模式的入口
├── process_manager.py    # 多进程编排器，负责启动、管理所有后台服务并建立通信管道
├── camera_manager.py     # 包含 Camera 类的摄像头硬件抽象层
├── ur_control.py         # 包含 ArmController 类的机器人硬件抽象层
├── lerobot_recorder.py   # LeRobot 数据集录制器进程，实现“先缓存后写入”逻辑
├── gello_control.py      # Gello 设备的接口封装
├── check_realsense.py    # 诊断工具，用于查找 RealSense 相机序列号
├── utils.py              # 辅助函数，如数据格式转换
├── constants.py          # 全局常量
├── ur_gripper_config.json # 机器人与夹爪的配置文件
├── camera_config.json    # 摄像头配置文件
└── process_manager_config.json # 系统主配置文件，指向其他配置
```

## 📄 许可证

本项目采用 [MIT License](https://opensource.org/licenses/MIT) 授权。