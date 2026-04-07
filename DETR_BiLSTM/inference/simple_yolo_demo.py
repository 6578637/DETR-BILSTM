import cv2
import os
from ultralytics import YOLO
import time

def main():
    # 设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, "..")
    
    # 视频路径
    video_path = os.path.join(project_root, "test_videos", "v2.mp4")
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    # 模型路径
    model_path = os.path.join(project_root, "..", "tempmodel", "yolo11n.pt")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return
    
    print(f"Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    
