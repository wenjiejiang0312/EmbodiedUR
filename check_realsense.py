#!/usr/bin/env python3
# coding=utf-8

"""
检查并列出所有连接的 Intel RealSense 设备及其序列号。

这是一个简单的诊断工具，用于：
1. 确认 RealSense 相机是否被系统正确识别。
2. 获取相机的准确序列号，以便在配置文件中使用。
3. 查看相机的基本信息，如型号、固件版本和USB连接类型。
"""

import pyrealsense2 as rs

def main():
    print("=" * 50)
    print("正在查找连接的 Intel RealSense 设备...")
    print("=" * 50)

    try:
        # 创建一个上下文对象。这是与 RealSense 设备交互的起点。
        context = rs.context()
        
        # 查询连接到系统的设备列表
        devices = context.query_devices()
        
        num_devices = len(devices)

        if num_devices == 0:
            print("\n未找到任何 RealSense 设备。")
            print("请检查：")
            print("  1. 相机是否已通过 USB 正确连接？")
            print("  2. USB 线缆和接口是否工作正常 (推荐使用 USB 3.0)？")
            print("  3. 相机是否已上电？")
            return

        print(f"\n找到了 {num_devices} 个 RealSense 设备:\n")

        # 遍历并打印每个设备的信息
        for i, dev in enumerate(devices):
            print(f"--- 设备 #{i+1} ---")
            
            # 获取并打印设备信息
            # RS2_CAMERA_INFO_NAME
            product_name = dev.get_info(rs.camera_info.name)
            print(f"  产品名称: {product_name}")

            # RS2_CAMERA_INFO_SERIAL_NUMBER (这是最重要的信息！)
            serial_number = dev.get_info(rs.camera_info.serial_number)
            print(f"  序列号  : {serial_number}")

            # RS2_CAMERA_INFO_FIRMWARE_VERSION
            firmware_version = dev.get_info(rs.camera_info.firmware_version)
            print(f"  固件版本: {firmware_version}")

            # RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR
            usb_type = dev.get_info(rs.camera_info.usb_type_descriptor)
            print(f"  USB 类型: {usb_type}")
            
            print("-" * 15 + "\n")

    except Exception as e:
        print(f"\n在查找设备时发生错误: {e}")
        print("请确保 librealsense SDK 已正确安装。")

if __name__ == "__main__":
    main()