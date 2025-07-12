# 该脚本已被修改为专用于启动单个UR机器人的服务

# --- 可配置区域 ---
# 如果未来需要更改IP或端口，请直接修改下面的值
ROBOT_IP_ADDRESS = "192.168.1.198"  # UR机器人的固定IP地址
SERVER_PORT = 6001                   # ZMQ服务器的端口
SERVER_HOSTNAME = "127.0.0.1"      # ZMQ服务器的主机名
# --- 配置结束 ---


# 导入必要的模块
from gello.robots.ur import URRobot
from gello.zmq_core.robot_node import ZMQServerRobot


def launch_ur_robot_server():
    """
    连接到指定IP的UR机器人并启动ZMQ服务。
    """
    print("--- 专用UR机器人服务器 ---")
    
    # 1. 连接到UR机器人
    # 使用上面配置中定义的固定IP地址
    print(f"正在连接UR机器人，IP地址: {ROBOT_IP_ADDRESS}...")
    try:
        robot_instance = URRobot(robot_ip=ROBOT_IP_ADDRESS)
        print("机器人连接成功！")
    except Exception as e:
        print(f"错误：无法连接到机器人。请检查IP地址和网络连接。")
        print(f"详细错误: {e}")
        return # 连接失败则退出

    # 2. 启动ZMQ服务器
    # ZMQ服务器将代理对机器人实例的访问
    server = ZMQServerRobot(robot_instance, port=SERVER_PORT, host=SERVER_HOSTNAME)
    print(f"在端口 {SERVER_PORT} 上启动机器人控制服务器...")
    print("服务器正在运行，等待客户端连接...")
    
    # 3. 开始服务
    server.serve()


def main():
    """程序主入口"""
    launch_ur_robot_server()


if __name__ == "__main__":
    # 直接运行主函数，不再需要tyro进行命令行解析
    main()