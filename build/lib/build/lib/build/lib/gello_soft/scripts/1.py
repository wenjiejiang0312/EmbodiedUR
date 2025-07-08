from dynamixel_sdk import *  # Uses Dynamixel SDK library

# 控制舵机的参数
DXL_ID = 1
BAUDRATE = 57600
DEVICENAME = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_A50285BI-if00-port0"

ADDR_OPERATING_MODE = 11          # 操作模式寄存器地址
OPERATING_MODE_CURRENT = 0        # 0 = Current (力矩模式)
ADDR_TORQUE_ENABLE = 64           # 启用力矩
TORQUE_DISABLE = 0
TORQUE_ENABLE = 1

# 初始化 Port 和 Packet Handler
portHandler = PortHandler(DEVICENAME)
packetHandler = PacketHandler(2.0)  # Protocol 2.0

# 打开串口
if portHandler.openPort():
    print("串口已打开")
else:
    print("打开串口失败")
    quit()

# 设置波特率
if portHandler.setBaudRate(BAUDRATE):
    print(f"波特率设置为 {BAUDRATE}")
else:
    print("波特率设置失败")
    quit()

# 1. 关闭力矩
dxl_comm_result, dxl_error = packetHandler.write1ByteTxRx(
    portHandler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_DISABLE
)
if dxl_comm_result != COMM_SUCCESS:
    print("通信失败:", packetHandler.getTxRxResult(dxl_comm_result))
elif dxl_error != 0:
    print("舵机错误:", packetHandler.getRxPacketError(dxl_error))
else:
    print("力矩关闭成功")

# 2. 设置为 Current 模式（力矩模式）
dxl_comm_result, dxl_error = packetHandler.write1ByteTxRx(
    portHandler, DXL_ID, ADDR_OPERATING_MODE, OPERATING_MODE_CURRENT
)
if dxl_comm_result != COMM_SUCCESS:
    print("通信失败:", packetHandler.getTxRxResult(dxl_comm_result))
elif dxl_error != 0:
    print("舵机错误:", packetHandler.getRxPacketError(dxl_error))
else:
    print("成功切换为力矩模式")

# 3. 重新启用力矩
dxl_comm_result, dxl_error = packetHandler.write1ByteTxRx(
    portHandler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_ENABLE
)
if dxl_comm_result != COMM_SUCCESS:
    print("通信失败:", packetHandler.getTxRxResult(dxl_comm_result))
elif dxl_error != 0:
    print("舵机错误:", packetHandler.getRxPacketError(dxl_error))
else:
    print("力矩重新启用成功")

# 关闭串口
portHandler.closePort()
