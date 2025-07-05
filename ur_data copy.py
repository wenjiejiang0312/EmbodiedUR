from rtde_receive import RTDEReceiveInterface
from robotiq_gripper import RobotiqGripper
import time


class UR5GripperController:
    # 假设夹爪完全关闭时对应的弧度值
    MAX_GRIPPER_ANGLE_RAD = 0.8  # 例如，大约 45 度

    def __init__(self, ur5_ip="192.168.1.198", gripper_ip="192.168.1.198", gripper_port=63352):
        self.ur5_ip = ur5_ip
        self.gripper_ip = gripper_ip
        self.gripper_port = gripper_port

        print("初始化 UR5 RTDE 接口...")
        self.rtde_receive = RTDEReceiveInterface(self.ur5_ip)

        print("初始化并连接 Robotiq 夹爪...")
        self.gripper = RobotiqGripper()
        self.gripper.connect(hostname=self.gripper_ip, port=self.gripper_port)
        self.gripper.activate()
        print("夹爪连接并激活完成。")

    def get_joint_positions(self):
        joint_positions = self.rtde_receive.getActualQ()
        print("当前 UR5 关节角度（单位：弧度）:")
        for i, angle in enumerate(joint_positions):
            print(f"  关节 {i + 1}: {angle:.4f} rad")
        return joint_positions

    def get_gripper_position(self):
        position = self.gripper.get_current_position()
        print(f"当前 Robotiq 夹爪位置: {position} (0=全开, 255=全关)")
        return position

    def get_full_robot_state(self):
        """
        获取机械臂关节角度和夹爪角度，并返回包含状态数据的字典。
        夹爪角度从 0 (全开) 到 MAX_GRIPPER_ANGLE_RAD (全关) 进行线性映射。
        """
        joint_positions = self.rtde_receive.getActualQ()
        gripper_position_raw = self.gripper.get_current_position()

        # 将夹爪位置从 0-255 映射到 0-MAX_GRIPPER_ANGLE_RAD
        # 0 (全开) -> 0 弧度, 255 (全关) -> MAX_GRIPPER_ANGLE_RAD 弧度
        gripper_angle_rad = (gripper_position_raw / 255.0) * self.MAX_GRIPPER_ANGLE_RAD

        # 组合关节角度和夹爪角度
        # 假设 joint_positions 已经是列表或元组，可以直接扩展
        # 如果是元组，需要先转换为列表再扩展
        full_joint_state = list(joint_positions) + [gripper_angle_rad]

        timestamp = time.time()

        print("当前 UR5 机械臂和夹爪状态:")
        for i, angle in enumerate(joint_positions):
            print(f"  关节 {i + 1}: {angle:.4f} rad")
        print(f"  夹爪角度: {gripper_angle_rad:.4f} rad (原始值: {gripper_position_raw})")
        print(f"  时间戳: {timestamp:.4f} s")

        return {
            'joint_state': full_joint_state,
            'timestamp': timestamp
        }

    def close_gripper(self, position=255, speed=255, force=10):
        print("正在闭合夹爪...")
        self.gripper.move_and_wait_for_pos(position=position, speed=speed, force=force)
        return self.get_gripper_position()

    def open_gripper(self, position=0, speed=255, force=10):
        print("正在打开夹爪...")
        self.gripper.move_and_wait_for_pos(position=position, speed=speed, force=force)
        return self.get_gripper_position()

    def shutdown(self):
        self.gripper.disconnect()
        print("控制器已关闭。")


# 使用示例
if __name__ == "__main__":
    controller = UR5GripperController()

    controller.get_joint_positions()
    controller.get_gripper_position()

    # 调用新增的函数
    robot_state = controller.get_full_robot_state()
    print(f"完整机器人状态: {robot_state}")

    controller.close_gripper()
    controller.open_gripper()

    controller.shutdown()