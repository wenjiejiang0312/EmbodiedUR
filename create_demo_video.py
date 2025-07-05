import cv2
import numpy as np
import os

def create_dummy_video(filename="test_video.mp4", width=640, height=480, fps=20, duration_seconds=5):
    """
    创建一个简单的模拟视频文件，包含变化的颜色方块。
    """
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 或 'XVID', 'MJPG'
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    if not out.isOpened():
        print(f"错误: 无法打开视频写入器或文件路径有问题: {filename}")
        return

    print(f"正在创建模拟视频: {filename} ({width}x{height} @ {fps}fps, {duration_seconds}秒)...")

    total_frames = fps * duration_seconds
    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8) # 黑色背景
        
        # 颜色和位置随时间变化
        color = (i * 10 % 255, i * 20 % 255, i * 30 % 255) # RGB
        x = (i * 5) % (width - 100) # 方块x坐标
        y = (i * 3) % (height - 100) # 方块y坐标
        
        cv2.rectangle(frame, (x, y), (x + 100, y + 100), color, -1) # 填充方块
        cv2.putText(frame, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        out.write(frame)

    out.release()
    print(f"模拟视频 '{filename}' 创建完成！")

if __name__ == "__main__":
    # 清理旧文件
    if os.path.exists("test_video.mp4"):
        os.remove("test_video.mp4")
        print("已删除旧的 test_video.mp4 文件。")
    create_dummy_video()