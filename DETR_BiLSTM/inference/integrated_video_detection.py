import matplotlib
# 设置matplotlib后端为TkAgg（Windows兼容）
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.widgets import Button
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
import warnings
import sys
import threading
from queue import Queue
import cv2
import os
import torch
import torch.nn as nn
from collections import deque
import math
from tkinter import Tk, filedialog
import tkinter as tk
from PIL import Image, ImageTk
import json
from datetime import datetime

warnings.filterwarnings('ignore')


# 定义BiLSTM+Transformer模型（与训练时相同）
class BiLSTMTransformer(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=128, num_layers=2,
                 num_heads=8, dropout=0.2, num_classes=3):
        super(BiLSTMTransformer, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.lstm_fc = nn.Linear(hidden_dim * 2, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )

        self.ln1 = nn.LayerNorm(hidden_dim * 2)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _create_mask(self, seq_lens, max_len):
        batch_size = len(seq_lens)
        mask = torch.ones(batch_size, max_len, dtype=torch.bool)
        for i, length in enumerate(seq_lens):
            if length < max_len:
                mask[i, length:] = False
        return mask

    def forward(self, x, seq_lens=None):
        batch_size, seq_len, _ = x.shape

        lstm_out, _ = self.lstm(x)
        lstm_out = self.ln1(lstm_out)
        lstm_out = self.dropout(lstm_out)

        lstm_out = self.lstm_fc(lstm_out)
        lstm_out = self.ln2(lstm_out)

        if seq_lens is not None:
            mask = self._create_mask(seq_lens, seq_len).to(x.device)
        else:
            mask = None

        transformer_out = self.transformer_encoder(lstm_out, src_key_padding_mask=mask)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(transformer_out)
            transformer_out = transformer_out.masked_fill(mask_expanded, 0)
            valid_counts = (~mask).float().sum(dim=1, keepdim=True)
            pooled = transformer_out.sum(dim=1) / valid_counts.clamp(min=1)
        else:
            pooled = transformer_out.mean(dim=1)

        output = self.fc(pooled)

        return output


class IntegratedVideoDetector:
    def __init__(self, yolo_model_path=None, bilstm_model_path=None, 
                 conf_threshold=0.25, iou_threshold=0.45):
        """
        初始化集成视频检测器
        
        Args:
            yolo_model_path: YOLO模型路径
            bilstm_model_path: BiLSTM模型路径
            conf_threshold: 置信度阈值
            iou_threshold: IOU阈值
        """
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # 模型路径
        self.yolo_model_path = yolo_model_path
        self.bilstm_model_path = bilstm_model_path
        
        # 阈值参数
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # 初始化模型
        self.yolo_model = None
        self.bilstm_model = None
        self.class_names = ['Normal', 'Rash', 'Accident']
        
        # 颜色映射
        self.behavior_colors = {
            'Normal': (0.0, 1.0, 0.0),  # 绿色
            'Rash': (1.0, 0.5, 0.0),    # 橙色
            'Accident': (1.0, 0.0, 0.0) # 红色
        }
        
        # 轨迹追踪
        self.track_history = {}
        self.track_trajectories = {}
        self.behavior_predictions = {}
        self.behavior_confidences = {}
        self.track_counter = {}
        self.last_prediction_frame = {}
        
        # 关键帧存储
        self.rash_keyframes = []  # 鲁莽驾驶关键帧
        self.accident_keyframes = []  # 事故驾驶关键帧
        self.rash_vehicles = {}  # 鲁莽驾驶车辆信息
        self.accident_vehicles = {}  # 事故驾驶车辆信息
        
        # 处理参数
        self.min_trajectory_length = 15
        self.prediction_interval = 15
        self.max_history_length = 50
        self.max_seq_len = 100
        
        # 队列和线程控制
        self.results_queue = Queue(maxsize=10)
        self.processing = False
        self.display_active = False
        
        # 视频信息
        self.video_path = None
        self.video_info = {}
        
        # 性能统计
        self.fps_history = deque(maxlen=30)
        self.start_time = time.time()
        self.total_frames_processed = 0
        
        # 加载模型
        self._load_models()
    
    def _load_models(self):
        """加载检测模型和行为分类模型"""
        # 加载YOLO模型
        if self.yolo_model_path and os.path.exists(self.yolo_model_path):
            print(f"Loading YOLO model from: {self.yolo_model_path}")
            self.yolo_model = YOLO(self.yolo_model_path)
            print(f"YOLO model loaded successfully")
        else:
            # 尝试默认路径 - 从当前目录(DETR_BiLSTM/inference)到tempmodel的路径是../../tempmodel
            default_yolo_path = os.path.join("..", "..", "tempmodel", "yolo11n.pt")
            if os.path.exists(default_yolo_path):
                print(f"Loading default YOLO model from: {default_yolo_path}")
                self.yolo_model = YOLO(default_yolo_path)
            else:
                # 尝试其他可能的模型
                alt_paths = [
                    os.path.join("..", "..", "tempmodel", "yolov8n.pt"),
                    os.path.join("..", "..", "tempmodel", "yolo11m.pt"),
                    os.path.join("..", "..", "tempmodel", "yolo26n.pt")
                ]
                for alt_path in alt_paths:
                    if os.path.exists(alt_path):
                        print(f"Loading YOLO model from: {alt_path}")
                        self.yolo_model = YOLO(alt_path)
                        break
                else:
                    print("Warning: YOLO model not found, detection will be disabled")
        
        # 加载BiLSTM模型
        if self.bilstm_model_path and os.path.exists(self.bilstm_model_path):
            print(f"Loading BiLSTM model from: {self.bilstm_model_path}")
            self.bilstm_model = self._load_bilstm_model(self.bilstm_model_path)
            print(f"BiLSTM model loaded successfully")
        else:
            # 尝试默认路径
            default_bilstm_path = os.path.join("..", "..", "tempmodel", "best_Bi_LSTM_model.pth")
            if os.path.exists(default_bilstm_path):
                print(f"Loading default BiLSTM model from: {default_bilstm_path}")
                self.bilstm_model = self._load_bilstm_model(default_bilstm_path)
            else:
                print("Warning: BiLSTM model not found, behavior classification will be disabled")
    
    def _load_bilstm_model(self, model_path):
        """加载BiLSTM模型"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 检查checkpoint的类型
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # 这是包含model_state_dict的检查点
                model_state_dict = checkpoint['model_state_dict']
                config = checkpoint.get('config', {
                    'input_dim': 7,
                    'hidden_dim': 128,
                    'num_layers': 2,
                    'num_heads': 8,
                    'dropout': 0.2,
                    'num_classes': 3
                })
            else:
                # 这可能是直接的状态字典
                model_state_dict = checkpoint
                config = {
                    'input_dim': 7,
                    'hidden_dim': 128,
                    'num_layers': 2,
                    'num_heads': 8,
                    'dropout': 0.2,
                    'num_classes': 3
                }
            
            # 创建模型
            model = BiLSTMTransformer(
                input_dim=config['input_dim'],
                hidden_dim=config['hidden_dim'],
                num_layers=config['num_layers'],
                num_heads=config['num_heads'],
                dropout=config['dropout'],
                num_classes=config['num_classes']
            ).to(self.device)
            
            # 加载权重
            model.load_state_dict(model_state_dict)
            model.eval()
            
            print(f"BiLSTM model loaded successfully with config: {config}")
            return model
        except Exception as e:
            print(f"Error loading BiLSTM model: {e}")
            print("Will use simple behavior prediction instead.")
            return None
    
    def _extract_features(self, trajectory):
        """从轨迹中提取特征"""
        features = []
        
        for i in range(len(trajectory)):
            bbox = trajectory[i]
            x1, y1, x2, y2 = bbox
            
            # 计算中心点
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            width = x2 - x1
            height = y2 - y1
            
            # 归一化
            center_x_norm = center_x / 1280.0
            center_y_norm = center_y / 720.0
            width_norm = width / 1280.0
            height_norm = height / 720.0
            
            # 计算速度
            if i == 0:
                velocity_x = 0.0
                velocity_y = 0.0
            else:
                prev_center_x = (trajectory[i-1][0] + trajectory[i-1][2]) / 2.0
                prev_center_y = (trajectory[i-1][1] + trajectory[i-1][3]) / 2.0
                velocity_x = (center_x - prev_center_x) / 1280.0
                velocity_y = (center_y - prev_center_y) / 720.0
            
            # 帧号归一化
            frame_norm = i / 1000.0
            
            features.append([
                center_x_norm, center_y_norm,
                width_norm, height_norm,
                velocity_x, velocity_y,
                frame_norm
            ])
        
        return np.array(features, dtype=np.float32)
    
    def _predict_behavior(self, track_id):
        """预测车辆行为"""
        if track_id not in self.track_trajectories:
            return "Normal", 0.99
        
        trajectory = self.track_trajectories[track_id]
        
        # 检查轨迹长度
        if len(trajectory) < self.min_trajectory_length:
            return "Normal", 0.99
        
        # 检查是否有BiLSTM模型
        if self.bilstm_model is None:
            # 如果没有模型，使用简单的启发式规则
            return self._simple_behavior_prediction(trajectory)
        
        # 提取特征
        features = self._extract_features(trajectory)
        
        # 截断或填充序列
        if len(features) > self.max_seq_len:
            features = features[:self.max_seq_len]
            seq_len = self.max_seq_len
        else:
            padding = np.zeros((self.max_seq_len - len(features), 7))
            features = np.vstack([features, padding])
            seq_len = len(features) - self.max_seq_len + len(features)
        
        # 转换为tensor
        sequence = torch.FloatTensor([features]).to(self.device)
        length = torch.tensor([seq_len], dtype=torch.long).to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.bilstm_model(sequence, length)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
        
        confidence = probabilities[0][predicted_class].item()
        behavior = self.class_names[predicted_class]
        
        return behavior, confidence
    
    def _simple_behavior_prediction(self, trajectory):
        """简单的行为预测（当没有模型时使用）"""
        if len(trajectory) < 10:
            return "Normal", 0.99
        
        # 计算平均速度
        speeds = []
        for i in range(1, len(trajectory)):
            x1_prev, y1_prev, x2_prev, y2_prev = trajectory[i-1]
            x1_curr, y1_curr, x2_curr, y2_curr = trajectory[i]
            
            center_prev = ((x1_prev + x2_prev)/2, (y1_prev + y2_prev)/2)
            center_curr = ((x1_curr + x2_curr)/2, (y1_curr + y2_curr)/2)
            
            speed = math.sqrt((center_curr[0] - center_prev[0])**2 + 
                             (center_curr[1] - center_prev[1])**2)
            speeds.append(speed)
        
        avg_speed = np.mean(speeds) if speeds else 0
        
        # 简单的规则
        if avg_speed > 50:  # 高速移动
            return "Rash", 0.7
        elif avg_speed < 5:  # 几乎静止
            return "Accident", 0.6
        else:
            return "Normal", 0.99
    
    def _update_track_history(self, track_id, bbox, frame_num, frame):
        """更新追踪历史和行为预测"""
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.max_history_length)
            self.track_trajectories[track_id] = deque(maxlen=self.max_history_length)
            self.track_counter[track_id] = 0
            self.last_prediction_frame[track_id] = -self.prediction_interval
        
        # 更新位置历史
        self.track_history[track_id].append(bbox)
        self.track_counter[track_id] += 1
        
        # 定期进行行为预测
        frames_since_last_prediction = frame_num - self.last_prediction_frame[track_id]
        if (frames_since_last_prediction >= self.prediction_interval and
                len(self.track_trajectories[track_id]) >= self.min_trajectory_length):
            
            behavior, confidence = self._predict_behavior(track_id)
            self.behavior_predictions[track_id] = behavior
            self.behavior_confidences[track_id] = confidence
            self.last_prediction_frame[track_id] = frame_num
            
            # 保存关键帧
            if behavior == "Rash" and confidence > 0.5:
                self._save_keyframe(track_id, frame, bbox, behavior, frame_num)
            elif behavior == "Accident" and confidence > 0.5:
                self._save_keyframe(track_id, frame, bbox, behavior, frame_num)
    
    def _save_keyframe(self, track_id, frame, bbox, behavior, frame_num):
        """保存关键帧"""
        x1, y1, x2, y2 = map(int, bbox)
        
        # 提取车辆区域（稍微扩大边界框）
        margin = 10
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(frame.shape[1], x2 + margin)
        y2 = min(frame.shape[0], y2 + margin)
        
        vehicle_img = frame[y1:y2, x1:x2]
        
        if vehicle_img.size == 0:
            return
        
        # 创建关键帧信息
        keyframe_info = {
            'track_id': track_id,
            'frame_num': frame_num,
            'bbox': (x1, y1, x2, y2),
            'timestamp': time.time(),
            'image': vehicle_img.copy()
        }
        
        # 保存到相应的列表
        if behavior == "Rash":
            self.rash_keyframes.append(keyframe_info)
            if track_id not in self.rash_vehicles:
                self.rash_vehicles[track_id] = []
            self.rash_vehicles[track_id].append(keyframe_info)
        elif behavior == "Accident":
            self.accident_keyframes.append(keyframe_info)
            if track_id not in self.accident_vehicles:
                self.accident_vehicles[track_id] = []
            self.accident_vehicles[track_id].append(keyframe_info)
    
    def process_video(self):
        """处理视频流"""
        try:
            print(f"Processing video: {self.video_path}")
            
            # 获取视频信息
            cap = cv2.VideoCapture(self.video_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            self.video_info = {
                'width': width,
                'height': height,
                'fps': fps,
                'frame_count': frame_count
            }
            
            print(f"Video resolution: {width} x {height}")
            print(f"Frame rate: {fps:.2f} FPS")
            print(f"Total frames: {frame_count}")
            
            cap.release()
            
            # 使用YOLO进行追踪
            if self.yolo_model is None:
                print("Error: YOLO model not loaded")
                return
            
            results = self.yolo_model.track(
                source=self.video_path,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                persist=True,
                tracker="bytetrack.yaml",
                stream=True,
                verbose=False,
                imgsz=640
            )
            
            self.processing = True
            processed_frame_count = 0
            last_fps_time = time.time()
            frame_count_since_last = 0
            
            for result in results:
                if not self.processing:
                    break
                
                frame_start_time = time.time()
                
                # 获取原始图像并转换为RGB
                original_image = cv2.cvtColor(result.orig_img.copy(), cv2.COLOR_BGR2RGB)
                
                # 准备当前帧的检测结果
                frame_detections = []
                vehicle_count = 0
                
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes.cpu().numpy()
                    
                    if hasattr(boxes, 'id') and boxes.id is not None:
                        for i, box in enumerate(boxes):
                            # 获取类别信息
                            cls_id = int(box.cls[0])
                            class_name = self.yolo_model.names[cls_id]
                            confidence = float(box.conf[0])
                            
                            # 只处理车辆类别
                            if class_name.lower() not in ['car', 'bus', 'truck', 'motorcycle']:
                                continue
                            
                            # 获取边界框坐标
                            x1, y1, x2, y2 = box.xyxy[0]
                            
                            # 获取追踪ID
                            track_id = int(box.id[0])
                            
                            # 更新追踪历史和行为预测
                            self._update_track_history(
                                track_id,
                                [float(x1), float(y1), float(x2), float(y2)],
                                processed_frame_count,
                                original_image
                            )
                            
                            # 获取行为预测
                            behavior = self.behavior_predictions.get(track_id, 'Normal')
                            behavior_confidence = self.behavior_confidences.get(track_id, 0.99)
                            
                            # 添加到当前帧检测结果
                            frame_detections.append({
                                'track_id': track_id,
                                'bbox': [x1, y1, x2, y2],
                                'class_name': class_name,
                                'confidence': confidence,
                                'behavior': behavior,
                                'behavior_confidence': behavior_confidence
                            })
                            
                            vehicle_count += 1
                
                # 计算FPS
                frame_count_since_last += 1
                current_time = time.time()
                if current_time - last_fps_time >= 1.0:
                    current_fps = frame_count_since_last / (current_time - last_fps_time)
                    self.fps_history.append(current_fps)
                    frame_count_since_last = 0
                    last_fps_time = current_time
                
                # 将结果放入队列
                if self.results_queue.full():
                    try:
                        self.results_queue.get_nowait()
                    except:
                        pass
                
                avg_fps = np.mean(self.fps_history) if self.fps_history else 0
                self.results_queue.put({
                    'frame': original_image,
                    'frame_num': processed_frame_count,
                    'vehicle_count': vehicle_count,
                    'width': width,
                    'height': height,
                    'detections': frame_detections,
                    'timestamp': time.time(),
                    'fps': avg_fps
                })
                
                processed_frame_count += 1
                self.total_frames_processed += 1
                
                if processed_frame_count % 100 == 0:
                    print(f"Processed {processed_frame_count} frames, "
                          f"Active tracks: {len(self.track_history)}, "
                          f"Avg FPS: {avg_fps:.1f}")
            
            print("\nVideo processing completed")
            print(f"Total unique vehicles tracked: {len(self.track_counter)}")
            print(f"Rash driving incidents: {len(self.rash_keyframes)}")
            print(f"Accident incidents: {len(self.accident_keyframes)}")
            self.processing = False
            
        except Exception as e:
            print(f"Error processing video: {e}")
            import traceback
            traceback.print_exc()
            self.processing = False
    
    # _draw_visualization 方法已被 _update_visualization 方法替代
    
    def display_results(self):
        """显示检测结果"""
        if not self.processing:
            print("Starting video processing...")
            self.processing_thread = threading.Thread(target=self.process_video)
            self.processing_thread.daemon = True
            self.processing_thread.start()
            # 等待更长时间确保视频处理开始
            time.sleep(5)
        
        self.display_active = True
        last_frame_num = -1
        fig = None
        
        try:
            # 创建初始图形
            fig, (ax_video, ax_rash, ax_accident) = plt.subplots(1, 3, figsize=(20, 8))
            plt.ion()  # 启用交互模式
            plt.show(block=False)
            
            while self.display_active and (self.processing or not self.results_queue.empty()):
                # 从队列获取最新帧
                if not self.results_queue.empty():
                    # 获取队列中所有帧，只保留最新的一帧
                    latest_data = None
                    while not self.results_queue.empty():
                        latest_data = self.results_queue.get_nowait()
                    
                    if latest_data and latest_data['frame_num'] > last_frame_num:
                        # 更新可视化
                        self._update_visualization(
                            fig, ax_video, ax_rash, ax_accident,
                            latest_data['frame'],
                            latest_data.get('detections', []),
                            latest_data['frame_num'],
                            latest_data['width'],
                            latest_data['height'],
                            latest_data.get('fps', 0)
                        )
                        last_frame_num = latest_data['frame_num']
                
                # 检查图形窗口是否仍然打开
                if not plt.fignum_exists(fig.number):
                    print("\nVisualization window closed by user.")
                    self.display_active = False
                    break
                
                # 短暂暂停以避免过度占用CPU
                plt.pause(0.01)
        
        except KeyboardInterrupt:
            print("\n\nVisualization interrupted by user.")
        except Exception as e:
            print(f"\nError in visualization: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.display_active = False
            self.processing = False
            
            # 等待处理线程结束
            if hasattr(self, 'processing_thread'):
                self.processing_thread.join(timeout=3.0)
            
            # 显示最终关键帧汇总
            self._show_final_summary()
            
            # 不要立即关闭图形窗口，让用户查看结果
            print("\n检测完成！请查看可视化窗口中的结果。")
            print("关闭图形窗口以返回主菜单...")
            
            # 等待用户关闭窗口
            if fig is not None and plt.fignum_exists(fig.number):
                plt.ioff()  # 关闭交互模式
                plt.show(block=True)  # 阻塞直到窗口关闭
            
            # 输出最终统计
            self._print_final_statistics()
    
    def _update_visualization(self, fig, ax_video, ax_rash, ax_accident, 
                             frame, detections, frame_num, width, height, fps):
        """更新可视化"""
        # 清除所有轴
        ax_video.clear()
        ax_rash.clear()
        ax_accident.clear()
        
        # 设置视频显示轴
        ax_video.imshow(frame)
        ax_video.axis('off')
        ax_video.set_title(f'Frame {frame_num} | FPS: {fps:.1f}', fontsize=12)
        
        # 绘制检测框和轨迹
        for det in detections:
            track_id = det['track_id']
            bbox = det['bbox']
            behavior = det['behavior']
            behavior_confidence = det['behavior_confidence']
            
            x1, y1, x2, y2 = bbox
            
            # 根据行为选择颜色
            behavior_color = self.behavior_colors.get(behavior, (0.5, 0.5, 0.5))
            
            # 绘制边界框
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2,
                edgecolor=behavior_color,
                facecolor='none',
                alpha=0.8
            )
            ax_video.add_patch(rect)
            
            # 添加标签
            label = f"ID:{track_id} {behavior}({behavior_confidence:.0%})"
            ax_video.text(
                x1, y1 - 5, label,
                fontsize=8, color='white',
                bbox=dict(boxstyle="round,pad=0.2", facecolor=behavior_color, alpha=0.8),
                verticalalignment='bottom'
            )
            
            # 绘制轨迹
            if track_id in self.track_history and len(self.track_history[track_id]) > 1:
                points = np.array(self.track_history[track_id])
                centers = np.array([[(p[0] + p[2])/2, (p[1] + p[3])/2] for p in points])
                ax_video.plot(centers[:, 0], centers[:, 1], color=behavior_color, linewidth=2, alpha=0.6)
        
        # 设置鲁莽驾驶关键帧显示
        ax_rash.axis('off')
        ax_rash.set_title(f'Rash Driving ({len(self.rash_keyframes)} incidents)', fontsize=12, color='orange')
        
        if self.rash_keyframes:
            # 显示最新的几个关键帧
            recent_rash = self.rash_keyframes[-min(4, len(self.rash_keyframes)):]
            for i, keyframe in enumerate(recent_rash):
                row = i // 2
                col = i % 2
                if row < 2:  # 最多显示4个
                    img = keyframe['image']
                    if img.size > 0:
                        ax_sub = ax_rash.inset_axes([col * 0.5, 0.8 - row * 0.4, 0.45, 0.35])
                        ax_sub.imshow(img)
                        ax_sub.axis('off')
                        ax_sub.set_title(f"ID:{keyframe['track_id']} F:{keyframe['frame_num']}", 
                                       fontsize=8, color='orange')
        else:
            ax_rash.text(0.5, 0.5, 'No rash driving detected', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax_rash.transAxes, fontsize=12, color='gray')
        
        # 设置事故驾驶关键帧显示
        ax_accident.axis('off')
        ax_accident.set_title(f'Accident ({len(self.accident_keyframes)} incidents)', fontsize=12, color='red')
        
        if self.accident_keyframes:
            # 显示最新的几个关键帧
            recent_accident = self.accident_keyframes[-min(4, len(self.accident_keyframes)):]
            for i, keyframe in enumerate(recent_accident):
                row = i // 2
                col = i % 2
                if row < 2:  # 最多显示4个
                    img = keyframe['image']
                    if img.size > 0:
                        ax_sub = ax_accident.inset_axes([col * 0.5, 0.8 - row * 0.4, 0.45, 0.35])
                        ax_sub.imshow(img)
                        ax_sub.axis('off')
                        ax_sub.set_title(f"ID:{keyframe['track_id']} F:{keyframe['frame_num']}", 
                                       fontsize=8, color='red')
        else:
            ax_accident.text(0.5, 0.5, 'No accident detected', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=ax_accident.transAxes, fontsize=12, color='gray')
        
        # 添加统计信息
        stats_text = f"Total Vehicles: {len(detections)}\nActive Tracks: {len(self.track_history)}"
        ax_video.text(0.02, 0.98, stats_text,
                     transform=ax_video.transAxes,
                     color='white',
                     fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7),
                     verticalalignment='top')
        
        plt.tight_layout()
        plt.draw()
    
    def _show_final_summary(self):
        """显示最终关键帧汇总"""
        if not self.rash_keyframes and not self.accident_keyframes:
            return
        
        print("\n生成最终关键帧汇总...")
        
        # 创建汇总图形
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # 鲁莽驾驶汇总
        ax_rash_summary = axes[0]
        ax_rash_summary.axis('off')
        ax_rash_summary.set_title(f'Rash Driving Summary ({len(self.rash_keyframes)} incidents)', 
                                 fontsize=14, color='orange', fontweight='bold')
        
        if self.rash_keyframes:
            # 显示所有鲁莽驾驶关键帧
            for i, keyframe in enumerate(self.rash_keyframes[-min(8, len(self.rash_keyframes)):]):
                row = i // 4
                col = i % 4
                if row < 2:  # 最多显示8个
                    img = keyframe['image']
                    if img.size > 0:
                        ax_sub = ax_rash_summary.inset_axes([col * 0.25, 0.8 - row * 0.4, 0.22, 0.35])
                        ax_sub.imshow(img)
                        ax_sub.axis('off')
                        ax_sub.set_title(f"ID:{keyframe['track_id']} F:{keyframe['frame_num']}", 
                                       fontsize=7, color='orange')
        else:
            ax_rash_summary.text(0.5, 0.5, 'No rash driving detected', 
                               horizontalalignment='center', verticalalignment='center',
                               transform=ax_rash_summary.transAxes, fontsize=12, color='gray')
        
        # 事故驾驶汇总
        ax_accident_summary = axes[1]
        ax_accident_summary.axis('off')
        ax_accident_summary.set_title(f'Accident Summary ({len(self.accident_keyframes)} incidents)', 
                                     fontsize=14, color='red', fontweight='bold')
        
        if self.accident_keyframes:
            # 显示所有事故驾驶关键帧
            for i, keyframe in enumerate(self.accident_keyframes[-min(8, len(self.accident_keyframes)):]):
                row = i // 4
                col = i % 4
                if row < 2:  # 最多显示8个
                    img = keyframe['image']
                    if img.size > 0:
                        ax_sub = ax_accident_summary.inset_axes([col * 0.25, 0.8 - row * 0.4, 0.22, 0.35])
                        ax_sub.imshow(img)
                        ax_sub.axis('off')
                        ax_sub.set_title(f"ID:{keyframe['track_id']} F:{keyframe['frame_num']}", 
                                       fontsize=7, color='red')
        else:
            ax_accident_summary.text(0.5, 0.5, 'No accident detected', 
                                   horizontalalignment='center', verticalalignment='center',
                                   transform=ax_accident_summary.transAxes, fontsize=12, color='gray')
        
        plt.tight_layout()
        plt.show(block=False)
        print("最终关键帧汇总已显示在图形窗口中。")
    
    def _print_final_statistics(self):
        """打印最终统计信息"""
        print("\n" + "=" * 70)
        print("FINAL STATISTICS")
        print("=" * 70)
        
        elapsed_time = time.time() - self.start_time
        avg_fps = self.total_frames_processed / elapsed_time if elapsed_time > 0 else 0
        
        print(f"Total frames processed: {self.total_frames_processed}")
        print(f"Total processing time: {elapsed_time:.2f} seconds")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Total unique vehicles tracked: {len(self.track_counter)}")
        print(f"Rash driving incidents: {len(self.rash_keyframes)}")
        print(f"Accident incidents: {len(self.accident_keyframes)}")
        
        # 保存关键帧
        self._save_keyframes()
        
        print("\nProgram completed successfully!")
        print("=" * 70)
    
    def _save_keyframes(self):
        """保存关键帧到文件"""
        output_dir = "detection_results"
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存鲁莽驾驶关键帧
        if self.rash_keyframes:
            rash_dir = os.path.join(output_dir, f"rash_{timestamp}")
            os.makedirs(rash_dir, exist_ok=True)
            
            for i, keyframe in enumerate(self.rash_keyframes):
                img_path = os.path.join(rash_dir, f"rash_id{keyframe['track_id']}_frame{keyframe['frame_num']}.jpg")
                cv2.imwrite(img_path, cv2.cvtColor(keyframe['image'], cv2.COLOR_RGB2BGR))
            
            print(f"Saved {len(self.rash_keyframes)} rash driving keyframes to: {rash_dir}")
        
        # 保存事故驾驶关键帧
        if self.accident_keyframes:
            accident_dir = os.path.join(output_dir, f"accident_{timestamp}")
            os.makedirs(accident_dir, exist_ok=True)
            
            for i, keyframe in enumerate(self.accident_keyframes):
                img_path = os.path.join(accident_dir, f"accident_id{keyframe['track_id']}_frame{keyframe['frame_num']}.jpg")
                cv2.imwrite(img_path, cv2.cvtColor(keyframe['image'], cv2.COLOR_RGB2BGR))
            
            print(f"Saved {len(self.accident_keyframes)} accident keyframes to: {accident_dir}")
    
    def run_detection(self):
        """运行检测"""
        # 检查视频文件
        if self.video_path is None or not os.path.exists(self.video_path):
            print(f"Error: Video file not found: {self.video_path}")
            return False
        
        video_file = Path(self.video_path)
        print(f"Video file found: {self.video_path}")
        print(f"File size: {video_file.stat().st_size / (1024 * 1024):.2f} MB")
        
        # 开始显示
        self.display_results()
        return True


class VideoDetectionApp:
    """视频检测应用程序"""
    def __init__(self):
        self.root = Tk()
        self.root.title("车辆检测与行为分析系统")
        self.root.geometry("800x600")
        
        # 检测器实例
        self.detector = None
        
        # 设置模型路径
        self.yolo_model_path = os.path.join("..", "..", "tempmodel", "yolo11n.pt")
        self.bilstm_model_path = os.path.join("..", "..", "tempmodel", "best_Bi_LSTM_model.pth")
        
        self.setup_ui()
    
    def setup_ui(self):
        """设置用户界面"""
        # 标题
        title_label = tk.Label(
            self.root,
            text="车辆检测与行为分析系统",
            font=("Arial", 24, "bold"),
            fg="#2c3e50"
        )
        title_label.pack(pady=20)
        
        # 系统描述
        desc_text = """本系统集成了YOLO车辆检测和BiLSTM行为分类模型，能够：
• 实时检测视频中的车辆
• 分析车辆驾驶行为（正常/鲁莽/事故）
• 提取并显示危险驾驶关键帧
• 自动保存检测结果"""
        
        desc_label = tk.Label(
            self.root,
            text=desc_text,
            font=("Arial", 12),
            justify=tk.LEFT,
            fg="#34495e"
        )
        desc_label.pack(pady=20, padx=40)
        
        # 模型状态显示
        self.model_status_frame = tk.Frame(self.root)
        self.model_status_frame.pack(pady=10)
        
        # 检测模型状态
        yolo_exists = os.path.exists(self.yolo_model_path)
        yolo_status = "✓ 已找到" if yolo_exists else "✗ 未找到"
        yolo_color = "green" if yolo_exists else "red"
        
        yolo_label = tk.Label(
            self.model_status_frame,
            text=f"检测模型 (YOLO): {yolo_status}",
            font=("Arial", 11),
            fg=yolo_color
        )
        yolo_label.grid(row=0, column=0, padx=20, pady=5)
        
        # 行为分类模型状态
        bilstm_exists = os.path.exists(self.bilstm_model_path)
        bilstm_status = "✓ 已找到" if bilstm_exists else "✗ 未找到"
        bilstm_color = "green" if bilstm_exists else "red"
        
        bilstm_label = tk.Label(
            self.model_status_frame,
            text=f"行为分类模型 (BiLSTM): {bilstm_status}",
            font=("Arial", 11),
            fg=bilstm_color
        )
        bilstm_label.grid(row=1, column=0, padx=20, pady=5)
        
        # 选择视频按钮
        self.select_button = tk.Button(
            self.root,
            text="选择视频并开始检测",
            command=self.select_and_start_detection,
            font=("Arial", 14, "bold"),
            bg="#3498db",
            fg="white",
            padx=30,
            pady=15,
            cursor="hand2"
        )
        self.select_button.pack(pady=30)
        
        # 状态显示
        self.status_label = tk.Label(
            self.root,
            text="等待选择视频...",
            font=("Arial", 12),
            fg="#7f8c8d"
        )
        self.status_label.pack(pady=10)
        
        # 使用默认测试视频按钮
        test_button = tk.Button(
            self.root,
            text="使用默认测试视频",
            command=self.use_default_video,
            font=("Arial", 11),
            bg="#95a5a6",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2"
        )
        test_button.pack(pady=10)
        
        # 退出按钮
        exit_button = tk.Button(
            self.root,
            text="退出系统",
            command=self.root.quit,
            font=("Arial", 11),
            bg="#e74c3c",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2"
        )
        exit_button.pack(pady=20)
    
    def select_video_file(self):
        """选择视频文件"""
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.flv"),
                ("All files", "*.*")
            ]
        )
        return file_path
    
    def select_and_start_detection(self):
        """选择视频并开始检测"""
        self.status_label.config(text="正在选择视频文件...", fg="#f39c12")
        self.root.update()
        
        video_path = self.select_video_file()
        
        if not video_path:
            self.status_label.config(text="未选择视频文件", fg="#e74c3c")
            return
        
        self.start_detection(video_path)
    
    def use_default_video(self):
        """使用默认测试视频"""
        self.status_label.config(text="正在查找默认测试视频...", fg="#f39c12")
        self.root.update()
        
        # 尝试使用默认测试视频
        test_videos_dir = os.path.join("..", "test_videos")
        if os.path.exists(test_videos_dir):
            test_videos = [f for f in os.listdir(test_videos_dir) if f.endswith(('.mp4', '.mov'))]
            if test_videos:
                video_path = os.path.join(test_videos_dir, test_videos[0])
                self.status_label.config(text=f"找到测试视频: {test_videos[0]}", fg="#27ae60")
                self.root.update()
                time.sleep(1)
                self.start_detection(video_path)
            else:
                self.status_label.config(text="错误：未找到测试视频文件", fg="#e74c3c")
        else:
            self.status_label.config(text="错误：未找到测试视频目录", fg="#e74c3c")
    
    def start_detection(self, video_path):
        """开始检测"""
        try:
            self.status_label.config(text="正在初始化检测器...", fg="#f39c12")
            self.root.update()
            
            # 创建检测器
            self.detector = IntegratedVideoDetector(
                yolo_model_path=self.yolo_model_path,
                bilstm_model_path=self.bilstm_model_path,
                conf_threshold=0.3,
                iou_threshold=0.45
            )
            
            self.detector.video_path = video_path
            
            # 隐藏主窗口
            self.root.withdraw()
            
            # 在控制台输出信息
            print("\n" + "=" * 60)
            print("INTEGRATED VEHICLE DETECTION AND BEHAVIOR ANALYSIS SYSTEM")
            print("=" * 60)
            print(f"\n视频文件: {video_path}")
            print(f"检测模型: {self.yolo_model_path if os.path.exists(self.yolo_model_path) else '未找到'}")
            print(f"行为分类模型: {self.bilstm_model_path if os.path.exists(self.bilstm_model_path) else '未找到'}")
            print(f"置信度阈值: {self.detector.conf_threshold}")
            print(f"IOU阈值: {self.detector.iou_threshold}")
            print("\n功能说明:")
            print("• 左侧显示实时视频检测结果")
            print("• 右上显示鲁莽驾驶车辆关键帧")
            print("• 右下显示事故驾驶车辆关键帧")
            print("• 检测完成后自动保存关键帧图片")
            print("\n关闭图形窗口以停止检测...")
            
            # 运行检测
            self.detector.run_detection()
            
            # 检测完成后显示主窗口
            self.root.deiconify()
            self.status_label.config(text="检测完成！可以选择新的视频", fg="#27ae60")
            
        except Exception as e:
            print(f"\n运行错误: {e}")
            import traceback
            traceback.print_exc()
            self.root.deiconify()
            self.status_label.config(text=f"错误: {str(e)}", fg="#e74c3c")
    
    def run(self):
        """运行应用程序"""
        self.root.mainloop()


def main():
    """主函数"""
    app = VideoDetectionApp()
    app.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n意外错误: {e}")
        import traceback
        traceback.print_exc()
