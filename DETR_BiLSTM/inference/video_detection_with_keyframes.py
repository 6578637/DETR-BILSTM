import matplotlib
# 设置matplotlib后端为TkAgg（Windows兼容）
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import time
from pathlib import Path
from ultralytics import YOLO
import warnings
import sys
import threading
from queue import Queue
from PIL import Image
import io
import os
import cv2
from tkinter import Tk, filedialog
import tkinter as tk

warnings.filterwarnings('ignore')


class VideoDetectionWithKeyframes:
    def __init__(self, model_path='../../tempmodel/yolo11n.pt', conf_threshold=0.25, iou_threshold=0.45):
        """
        初始化视频检测器（带关键帧保存功能）
        
        Args:
            model_path: YOLO模型路径
            conf_threshold: 置信度阈值
            iou_threshold: IOU阈值
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.video_path = None
        
        # 初始化模型
        print("Loading YOLO model...")
        self.model = YOLO(model_path)
        print(f"Model loaded: {model_path}")
        
        # 颜色映射用于不同类别
        self.colors = plt.cm.tab20(np.linspace(0, 1, 80))
        
        # 设置matplotlib
        plt.rcParams['figure.figsize'] = [14, 8]
        plt.rcParams['figure.dpi'] = 100
        
        # 用于存储视频处理结果
        self.results_queue = Queue(maxsize=10)
        self.processing = False
        
        # 关键帧存储
        self.rash_keyframes = []  # 鲁莽驾驶关键帧
        self.accident_keyframes = []  # 事故驾驶关键帧
        self.dangerous_vehicles = {}  # 危险车辆信息
        
        # 车辆追踪历史
        self.track_history = {}
        self.track_counter = {}
        
        # 行为检测参数
        self.min_track_length = 10  # 最小追踪长度才开始行为分析
        self.speed_threshold = 30  # 速度阈值（像素/帧）
        
        # 关键帧序列参数
        self.keyframe_sequence_length = 5  # 每个关键帧序列的长度（帧数）
        self.keyframe_buffer = {}  # 用于存储最近几帧的缓冲区
        self.max_buffer_size = 10  # 缓冲区最大大小
    
    def select_video_file(self):
        """选择视频文件"""
        root = Tk()
        root.withdraw()  # 隐藏主窗口
        
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.flv"),
                ("All files", "*.*")
            ]
        )
        
        root.destroy()
        return file_path
    
    def _analyze_vehicle_behavior(self, track_id, current_bbox, frame_num):
        """分析车辆行为"""
        if track_id not in self.track_history:
            self.track_history[track_id] = []
            self.track_counter[track_id] = 0
        
        # 添加当前边界框到历史
        self.track_history[track_id].append({
            'frame_num': frame_num,
            'bbox': current_bbox,
            'timestamp': time.time()
        })
        self.track_counter[track_id] += 1
        
        # 保持历史长度
        if len(self.track_history[track_id]) > 50:
            self.track_history[track_id] = self.track_history[track_id][-50:]
        
        # 如果追踪长度足够，分析行为
        if len(self.track_history[track_id]) >= self.min_track_length:
            return self._detect_dangerous_behavior(track_id, current_bbox, frame_num)
        
        return None, 0.0
    
    def _detect_dangerous_behavior(self, track_id, current_bbox, frame_num):
        """检测危险行为"""
        history = self.track_history[track_id]
        
        # 计算平均速度
        if len(history) >= 2:
            # 获取最近几个位置
            recent_positions = history[-min(10, len(history)):]
            
            # 计算位移
            total_displacement = 0
            for i in range(1, len(recent_positions)):
                prev_bbox = recent_positions[i-1]['bbox']
                curr_bbox = recent_positions[i]['bbox']
                
                # 计算中心点
                prev_center = ((prev_bbox[0] + prev_bbox[2])/2, (prev_bbox[1] + prev_bbox[3])/2)
                curr_center = ((curr_bbox[0] + curr_bbox[2])/2, (curr_bbox[1] + curr_bbox[3])/2)
                
                # 计算位移
                displacement = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                      (curr_center[1] - prev_center[1])**2)
                total_displacement += displacement
            
            avg_speed = total_displacement / (len(recent_positions) - 1) if len(recent_positions) > 1 else 0
            
            # 检测鲁莽驾驶（高速移动）
            if avg_speed > self.speed_threshold:
                return "rash", avg_speed
            
            # 检测事故（几乎静止但之前有高速移动）
            if avg_speed < 5 and len(history) > 20:
                # 检查之前是否有高速移动
                earlier_positions = history[-20:-10]
                earlier_speed = 0
                if len(earlier_positions) >= 2:
                    earlier_displacement = 0
                    for i in range(1, len(earlier_positions)):
                        prev_bbox = earlier_positions[i-1]['bbox']
                        curr_bbox = earlier_positions[i]['bbox']
                        prev_center = ((prev_bbox[0] + prev_bbox[2])/2, (prev_bbox[1] + prev_bbox[3])/2)
                        curr_center = ((curr_bbox[0] + curr_bbox[2])/2, (curr_bbox[1] + curr_bbox[3])/2)
                        earlier_displacement += np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                                       (curr_center[1] - prev_center[1])**2)
                    earlier_speed = earlier_displacement / (len(earlier_positions) - 1) if len(earlier_positions) > 1 else 0
                
                if earlier_speed > self.speed_threshold:
                    return "accident", avg_speed
        
        return None, 0.0
    
    def _save_keyframe_sequence(self, track_id, current_frame, bbox, behavior, frame_num, speed):
        """保存关键帧序列（检测到危险行为时保存前后几帧）"""
        # 如果这是该车辆第一次检测到危险行为，初始化缓冲区
        if track_id not in self.keyframe_buffer:
            self.keyframe_buffer[track_id] = []
        
        # 创建当前帧的关键帧信息
        x1, y1, x2, y2 = map(int, bbox)
        
        # 提取车辆区域（扩大边界框，显示更多上下文）
        margin = 50  # 增加margin以显示更多周围环境
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(current_frame.shape[1], x2 + margin)
        y2 = min(current_frame.shape[0], y2 + margin)
        
        vehicle_img = current_frame[y1:y2, x1:x2]
        
        if vehicle_img.size == 0:
            return
        
        # 创建关键帧信息
        keyframe_info = {
            'track_id': track_id,
            'frame_num': frame_num,
            'bbox': (x1, y1, x2, y2),
            'behavior': behavior,
            'speed': speed,
            'timestamp': time.time(),
            'image': vehicle_img.copy(),
            'full_frame': current_frame.copy()  # 保存完整帧用于翻页查看
        }
        
        # 添加到缓冲区
        self.keyframe_buffer[track_id].append(keyframe_info)
        
        # 保持缓冲区大小
        if len(self.keyframe_buffer[track_id]) > self.max_buffer_size:
            self.keyframe_buffer[track_id] = self.keyframe_buffer[track_id][-self.max_buffer_size:]
        
        # 如果缓冲区中有足够多的帧，保存一个序列
        if len(self.keyframe_buffer[track_id]) >= self.keyframe_sequence_length:
            # 获取序列中的关键帧
            sequence = self.keyframe_buffer[track_id][-self.keyframe_sequence_length:]
            
            # 保存到相应的列表
            if behavior == "rash":
                self.rash_keyframes.extend(sequence)
                if track_id not in self.dangerous_vehicles:
                    self.dangerous_vehicles[track_id] = []
                self.dangerous_vehicles[track_id].extend(sequence)
                print(f"检测到鲁莽驾驶车辆 ID:{track_id} 速度:{speed:.1f} 像素/帧 (保存{len(sequence)}帧序列)")
            elif behavior == "accident":
                self.accident_keyframes.extend(sequence)
                if track_id not in self.dangerous_vehicles:
                    self.dangerous_vehicles[track_id] = []
                self.dangerous_vehicles[track_id].extend(sequence)
                print(f"检测到事故车辆 ID:{track_id} (保存{len(sequence)}帧序列)")
            
            # 清空该车辆的缓冲区，避免重复保存
            self.keyframe_buffer[track_id] = []
    
    def _save_keyframe(self, track_id, frame, bbox, behavior, frame_num, speed):
        """保存关键帧（向后兼容）"""
        self._save_keyframe_sequence(track_id, frame, bbox, behavior, frame_num, speed)
    
    def process_video_stream(self):
        """处理视频流（每秒检测三帧）"""
        try:
            print(f"Processing video: {self.video_path}")
            
            # 获取视频帧率
            cap = cv2.VideoCapture(self.video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            
            if fps <= 0:
                fps = 30  # 默认帧率
                
            print(f"Video FPS: {fps:.2f}")
            
            # 计算跳帧间隔：每秒检测3帧
            # 例如：30fps的视频，每秒检测3帧，每10帧检测1帧
            frames_per_second = fps
            target_fps = 6  # 每秒检测3帧
            skip_interval = max(1, int(frames_per_second / target_fps))
            print(f"Skip interval: 每 {skip_interval} 帧检测1帧 (每秒检测 {target_fps} 帧)")
            
            # 直接使用YOLO处理视频流
            results = self.model.predict(
                source=self.video_path,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                stream=True,  # 使用流模式
                verbose=False
            )
            
            self.processing = True
            frame_count = 0
            processed_frame_count = 0
            
            for result in results:
                if not self.processing:
                    break
                
                # 跳过不需要处理的帧（每秒只处理3帧）
                if frame_count % skip_interval != 0:
                    frame_count += 1
                    continue
                
                # 获取带标注的帧
                annotated_frame = result.plot(labels=True, line_width=2, font_size=10)
                
                # 转换为RGB（用于matplotlib显示）
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
                # 分析检测结果
                frame_detections = []
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes.cpu().numpy()
                    
                    for i, box in enumerate(boxes):
                        # 获取类别信息
                        cls_id = int(box.cls[0])
                        class_name = self.model.names[cls_id]
                        confidence = float(box.conf[0])
                        
                        # 只处理车辆类别
                        if class_name.lower() not in ['car', 'bus', 'truck', 'motorcycle']:
                            continue
                        
                        # 获取边界框坐标
                        x1, y1, x2, y2 = box.xyxy[0]
                        
                        # 获取追踪ID（如果有）
                        track_id = i
                        if hasattr(boxes, 'id') and boxes.id is not None:
                            track_id = int(box.id[i]) if i < len(box.id) else i
                        
                        # 分析车辆行为
                        behavior, speed = self._analyze_vehicle_behavior(
                            track_id, [float(x1), float(y1), float(x2), float(y2)], frame_count
                        )
                        
                        # 如果检测到危险行为，保存关键帧
                        if behavior:
                            self._save_keyframe(
                                track_id, rgb_frame, 
                                [float(x1), float(y1), float(x2), float(y2)], 
                                behavior, frame_count, speed
                            )
                        
                        # 添加到当前帧检测结果
                        frame_detections.append({
                            'track_id': track_id,
                            'bbox': [x1, y1, x2, y2],
                            'class_name': class_name,
                            'confidence': confidence,
                            'behavior': behavior if behavior else 'normal',
                            'speed': speed if behavior else 0
                        })
                
                # 将结果放入队列
                if self.results_queue.full():
                    self.results_queue.get()  # 移除最旧的一帧
                
                self.results_queue.put({
                    'frame': rgb_frame,
                    'result': result,
                    'frame_num': frame_count,
                    'detections': frame_detections
                })
                
                processed_frame_count += 1
                frame_count += 1
                
                # 每处理10帧打印一次进度
                if processed_frame_count % 10 == 0:
                    print(f"Processed {processed_frame_count} frames (total frames: {frame_count})")
                    if self.rash_keyframes:
                        print(f"  Detected {len(self.rash_keyframes)} rash driving incidents")
                    if self.accident_keyframes:
                        print(f"  Detected {len(self.accident_keyframes)} accident incidents")
            
            print("Video processing completed")
            print(f"Total frames: {frame_count}, Processed frames: {processed_frame_count}")
            print(f"Processing rate: {processed_frame_count / (frame_count / fps):.2f} frames per second")
            self.processing = False
            
        except Exception as e:
            print(f"Error processing video: {e}")
            import traceback
            traceback.print_exc()
            self.processing = False
    
    def display_results(self):
        """显示检测结果"""
        if not self.processing:
            print("Starting video processing...")
            # 启动视频处理线程
            self.processing_thread = threading.Thread(target=self.process_video_stream)
            self.processing_thread.daemon = True
            self.processing_thread.start()
            
            # 等待几秒让队列有数据
            time.sleep(2)
        
        # 创建图形和轴 - 使用1行3列布局
        fig, (ax_video, ax_rash, ax_accident) = plt.subplots(1, 3, figsize=(20, 8))
        plt.tight_layout()
        
        # 添加标题
        fig.suptitle('Vehicle Detection with Dangerous Behavior Analysis', fontsize=16, y=0.95)
        
        # 初始化图像显示
        img_display = ax_video.imshow(np.zeros((480, 640, 3), dtype=np.uint8))
        ax_video.axis('off')
        ax_video.set_title('Real-time Detection', fontsize=12)
        
        # 初始化关键帧显示
        ax_rash.axis('off')
        ax_rash.set_title('Rash Driving Keyframes', fontsize=12, color='orange')
        
        ax_accident.axis('off')
        ax_accident.set_title('Accident Keyframes', fontsize=12, color='red')
        
        # 添加信息文本
        info_text = ax_video.text(
            0.02, 0.98,
            'Initializing...',
            transform=ax_video.transAxes,
            color='white',
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7),
            verticalalignment='top'
        )
        
        # 计时变量
        start_time = time.time()
        fps_counter = 0
        fps = 0
        last_frame_time = time.time()
        last_frame_num = -1
        
        def update(frame_num):
            nonlocal fps_counter, fps, start_time, last_frame_time, last_frame_num
            
            try:
                # 从队列获取最新帧
                if not self.results_queue.empty():
                    data = self.results_queue.get_nowait()
                    rgb_frame = data['frame']
                    result = data['result']
                    frame_num = data['frame_num']
                    detections = data.get('detections', [])
                    
                    # 更新主视频显示
                    img_display.set_array(rgb_frame)
                    ax_video.set_xlim(0, rgb_frame.shape[1])
                    ax_video.set_ylim(rgb_frame.shape[0], 0)
                    
                    # 计算FPS
                    current_time = time.time()
                    fps_counter += 1
                    
                    if current_time - start_time >= 1.0:
                        fps = fps_counter / (current_time - start_time)
                        fps_counter = 0
                        start_time = current_time
                    
                    # 更新信息文本
                    total_objects = len(detections)
                    info_text.set_text(f'Frame: {frame_num} | FPS: {fps:.1f} | Vehicles: {total_objects}')
                    
                    # 显示检测到的类别和数量
                    if total_objects > 0:
                        class_counts = {}
                        behavior_counts = {'normal': 0, 'rash': 0, 'accident': 0}
                        for det in detections:
                            cls_name = det['class_name']
                            behavior = det['behavior']
                            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                            behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1
                        
                        # 在图像上显示统计
                        stats_text = f"Vehicles: {total_objects}\n"
                        for cls_name, count in class_counts.items():
                            stats_text += f"{cls_name}: {count}\n"
                        
                        stats_text += f"\nRash: {behavior_counts['rash']}\n"
                        stats_text += f"Accident: {behavior_counts['accident']}"
                        
                        if hasattr(ax_video, 'stats_text_obj'):
                            ax_video.stats_text_obj.remove()
                        ax_video.stats_text_obj = ax_video.text(
                            0.02, 0.02,
                            stats_text,
                            transform=ax_video.transAxes,
                            color='white',
                            fontsize=9,
                            bbox=dict(boxstyle="round,pad=0.3", facecolor='green', alpha=0.7),
                            verticalalignment='bottom'
                        )
                    
                    last_frame_time = current_time
                    last_frame_num = frame_num
                    
                    # 更新关键帧显示
                    self._update_keyframe_display(ax_rash, ax_accident)
                
                else:
                    # 队列为空，显示等待信息
                    if time.time() - last_frame_time > 5:  # 5秒没有新帧
                        info_text.set_text(f'Waiting for frames... (Last: {last_frame_num})')
                
                return img_display, info_text
            
            except Exception as e:
                print(f"Error updating display: {e}")
                return img_display, info_text
        
        # 设置动画更新间隔（毫秒）
        interval = 33  # 约30FPS
        
        try:
            from matplotlib.animation import FuncAnimation
            ani = FuncAnimation(
                fig, update,
                frames=None,
                interval=interval,
                blit=True,
                cache_frame_data=False
            )
            
            # 显示图形
            plt.show()
            
        except KeyboardInterrupt:
            print("\nDetection interrupted by user.")
        except Exception as e:
            print(f"Error in animation: {e}")
        finally:
            self.processing = False
            if hasattr(self, 'processing_thread'):
                self.processing_thread.join(timeout=1.0)
            
            # 显示最终统计
            self._print_final_statistics()
            
            # 不自动关闭窗口，让用户手动关闭
            print("\n检测完成！关键帧已保存。")
            print("请查看关键帧查看器（如果有关键帧被检测到）。")
            print("关闭所有图形窗口以退出程序。")
            
            # 如果有检测到的关键帧，显示关键帧查看器
            if self.rash_keyframes or self.accident_keyframes:
                self._show_keyframe_viewer()
            
            # 保持主窗口打开，直到用户手动关闭
            if plt.fignum_exists(fig.number):
                plt.ioff()  # 关闭交互模式
                plt.show(block=True)  # 阻塞直到窗口关闭
            print("Display closed.")
    
    def _update_keyframe_display(self, ax_rash, ax_accident):
        """更新关键帧显示"""
        # 清除之前的显示
        ax_rash.clear()
        ax_accident.clear()
        
        ax_rash.axis('off')
        ax_rash.set_title(f'Rash Driving ({len(self.rash_keyframes)})', fontsize=12, color='orange')
        
        ax_accident.axis('off')
        ax_accident.set_title(f'Accident ({len(self.accident_keyframes)})', fontsize=12, color='red')
        
        # 显示鲁莽驾驶关键帧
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
                        ax_sub.set_title(f"ID:{keyframe['track_id']}", fontsize=8, color='orange')
        else:
            ax_rash.text(0.5, 0.5, 'No rash driving\ndetected yet', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax_rash.transAxes, fontsize=10, color='gray')
        
        # 显示事故驾驶关键帧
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
                        ax_sub.set_title(f"ID:{keyframe['track_id']}", fontsize=8, color='red')
        else:
            ax_accident.text(0.5, 0.5, 'No accident\ndetected yet', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=ax_accident.transAxes, fontsize=10, color='gray')
    
    def _show_keyframe_viewer(self):
        """显示关键帧查看器（支持翻页）"""
        if not self.rash_keyframes and not self.accident_keyframes:
            return
        
        print("\n正在启动关键帧查看器...")
        
        # 创建关键帧查看器
        viewer = KeyframeViewer(self.rash_keyframes, self.accident_keyframes)
        viewer.show()
    
    def _print_final_statistics(self):
        """打印最终统计信息"""
        print("\n" + "=" * 70)
        print("FINAL STATISTICS")
        print("=" * 70)
        
        print(f"Total rash driving incidents: {len(self.rash_keyframes)}")
        print(f"Total accident incidents: {len(self.accident_keyframes)}")
        print(f"Total dangerous vehicles detected: {len(self.dangerous_vehicles)}")
        
        # 保存关键帧
        self._save_keyframes_to_file()
        
        print("\nProgram completed successfully!")
        print("=" * 70)
    
    def _save_keyframes_to_file(self):
        """保存关键帧到文件"""
        output_dir = "detection_keyframes"
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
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
        if self.video_path is None:
            print("Error: No video file selected")
            return False
        
        video_file = Path(self.video_path)
        if not video_file.exists():
            print(f"Error: Video file not found: {self.video_path}")
            return False
        
        print(f"Video file found: {self.video_path}")
        print(f"File size: {video_file.stat().st_size / (1024 * 1024):.2f} MB")
        
        # 开始显示
        self.display_results()
        return True


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("VIDEO DETECTION WITH KEYFRAME EXTRACTION")
    print("=" * 60)
    
    # 创建检测器
    detector = VideoDetectionWithKeyframes(
        model_path='../../tempmodel/yolo11n.pt',
        conf_threshold=0.3,
        iou_threshold=0.45
    )
    
    # 选择视频文件
    print("\n请选择要检测的视频文件...")
    video_path = detector.select_video_file()
    
    if not video_path:
        print("未选择视频文件，使用默认测试视频")
        # 尝试使用默认测试视频
        test_videos_dir = os.path.join("..", "test_videos")
        if os.path.exists(test_videos_dir):
            test_videos = [f for f in os.listdir(test_videos_dir) if f.endswith(('.mp4', '.mov'))]
            if test_videos:
                video_path = os.path.join(test_videos_dir, test_videos[0])
                print(f"使用测试视频: {video_path}")
            else:
                print("错误：未找到测试视频文件")
                return
        else:
            print("错误：未找到测试视频目录")
            return
    
    detector.video_path = video_path
    
    print("\n系统配置:")
    print(f"• 视频文件: {video_path}")
    print(f"• 检测模型: {detector.model_path}")
    print(f"• 置信度阈值: {detector.conf_threshold}")
    print(f"• IOU阈值: {detector.iou_threshold}")
    
    print("\n功能说明:")
    print("• 左侧显示实时视频检测结果")
    print("• 右上显示鲁莽驾驶车辆关键帧")
    print("• 右下显示事故驾驶车辆关键帧")
    print("• 检测完成后自动保存关键帧图片")
    print("\n关闭图形窗口以停止检测...")
    
    # 运行检测
    try:
        detector.run_detection()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n运行错误: {e}")
        import traceback
        traceback.print_exc()


class KeyframeViewer:
    """关键帧查看器（支持翻页，显示序列，可过滤）"""
    def __init__(self, rash_keyframes, accident_keyframes):
        self.rash_keyframes = rash_keyframes
        self.accident_keyframes = accident_keyframes
        
        # 显示模式：'all'（全部）、'rash'（鲁莽驾驶）、'accident'（事故驾驶）
        self.display_mode = 'all'
        
        # 当前查看的车辆索引和帧索引
        self.current_vehicle_idx = 0
        self.current_frame_idx = 0
        
        # 按车辆ID和帧号组织关键帧序列
        self.vehicle_sequences = self._organize_keyframes_by_vehicle()
        
        # 获取所有车辆ID（根据当前显示模式过滤）
        self._update_filtered_vehicle_ids()
        
        # 创建图形
        self.fig, ((self.ax_main, self.ax_sequence), (self.ax_info, self.ax_vehicle)) = plt.subplots(2, 2, figsize=(18, 12))
        plt.tight_layout()
        
        # 设置标题
        self.fig.suptitle('Keyframe Sequence Viewer (Use Arrow Keys to Navigate)', fontsize=16, y=0.98)
        
        # 连接键盘事件
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
    
    def _update_filtered_vehicle_ids(self):
        """根据显示模式更新过滤后的车辆ID列表"""
        if self.display_mode == 'all':
            self.filtered_vehicle_ids = list(self.vehicle_sequences.keys())
        elif self.display_mode == 'rash':
            self.filtered_vehicle_ids = [
                vid for vid, data in self.vehicle_sequences.items() 
                if data['behavior'] == 'rash'
            ]
        elif self.display_mode == 'accident':
            self.filtered_vehicle_ids = [
                vid for vid, data in self.vehicle_sequences.items() 
                if data['behavior'] == 'accident'
            ]
        
        # 如果当前索引超出范围，重置索引
        if not self.filtered_vehicle_ids:
            self.current_vehicle_idx = 0
            self.current_frame_idx = 0
        elif self.current_vehicle_idx >= len(self.filtered_vehicle_ids):
            self.current_vehicle_idx = len(self.filtered_vehicle_ids) - 1
            self.current_frame_idx = 0
        else:
            # 确保帧索引在范围内
            current_vehicle_id = self.filtered_vehicle_ids[self.current_vehicle_idx]
            keyframes = self.vehicle_sequences[current_vehicle_id]['keyframes']
            if self.current_frame_idx >= len(keyframes):
                self.current_frame_idx = len(keyframes) - 1 if keyframes else 0
    
    def _organize_keyframes_by_vehicle(self):
        """按车辆ID组织关键帧"""
        vehicle_sequences = {}
        
        # 处理鲁莽驾驶关键帧
        for keyframe in self.rash_keyframes:
            track_id = keyframe['track_id']
            behavior = keyframe['behavior']
            
            # 如果车辆ID已经存在，检查行为是否一致
            if track_id in vehicle_sequences:
                # 如果现有行为是'accident'但新关键帧是'rash'，保持'accident'（更严重）
                if vehicle_sequences[track_id]['behavior'] == 'accident' and behavior == 'rash':
                    # 保持'accident'行为，但添加关键帧
                    vehicle_sequences[track_id]['keyframes'].append(keyframe)
                else:
                    # 更新行为（如果从'rash'变为'accident'）
                    if behavior == 'accident':
                        vehicle_sequences[track_id]['behavior'] = 'accident'
                    vehicle_sequences[track_id]['keyframes'].append(keyframe)
                    
                    # 更新最大速度
                    if behavior == 'rash' and keyframe['speed'] > vehicle_sequences[track_id]['max_speed']:
                        vehicle_sequences[track_id]['max_speed'] = keyframe['speed']
            else:
                # 新车辆
                vehicle_sequences[track_id] = {
                    'behavior': behavior,
                    'keyframes': [keyframe],
                    'max_speed': keyframe['speed'] if behavior == 'rash' else 0
                }
        
        # 处理事故驾驶关键帧（确保所有事故车辆都被包含）
        for keyframe in self.accident_keyframes:
            track_id = keyframe['track_id']
            behavior = keyframe['behavior']
            
            if track_id not in vehicle_sequences:
                # 新事故车辆
                vehicle_sequences[track_id] = {
                    'behavior': 'accident',
                    'keyframes': [keyframe],
                    'max_speed': 0
                }
            else:
                # 车辆已存在，确保行为是'accident'
                vehicle_sequences[track_id]['behavior'] = 'accident'
                # 添加关键帧（如果尚未添加）
                if keyframe not in vehicle_sequences[track_id]['keyframes']:
                    vehicle_sequences[track_id]['keyframes'].append(keyframe)
        
        # 按帧号排序每个车辆的关键帧
        for track_id in vehicle_sequences:
            # 去重并排序
            unique_keyframes = []
            seen_frames = set()
            for kf in vehicle_sequences[track_id]['keyframes']:
                frame_key = (kf['frame_num'], tuple(kf['bbox']))
                if frame_key not in seen_frames:
                    seen_frames.add(frame_key)
                    unique_keyframes.append(kf)
            
            # 按帧号排序
            unique_keyframes.sort(key=lambda x: x['frame_num'])
            vehicle_sequences[track_id]['keyframes'] = unique_keyframes
        
        # 打印调试信息
        print(f"\n车辆组织统计:")
        print(f"总车辆数: {len(vehicle_sequences)}")
        rash_count = sum(1 for v in vehicle_sequences.values() if v['behavior'] == 'rash')
        accident_count = sum(1 for v in vehicle_sequences.values() if v['behavior'] == 'accident')
        print(f"鲁莽驾驶车辆: {rash_count}")
        print(f"事故驾驶车辆: {accident_count}")
        
        # 打印每个车辆的信息
        for track_id, data in vehicle_sequences.items():
            print(f"车辆 ID:{track_id} 行为:{data['behavior']} 关键帧数:{len(data['keyframes'])}")
        
        return vehicle_sequences
    
    def _on_key_press(self, event):
        """处理键盘事件"""
        if not self.filtered_vehicle_ids:
            return
        
        # 切换显示模式
        if event.key == 'a' or event.key == 'A':
            # 显示所有
            self.display_mode = 'all'
            self._update_filtered_vehicle_ids()
            print(f"显示模式: 全部 ({len(self.filtered_vehicle_ids)} 辆车)")
            self._update_display()
            return
        elif event.key == 'r' or event.key == 'R':
            # 只显示鲁莽驾驶
            self.display_mode = 'rash'
            self._update_filtered_vehicle_ids()
            print(f"显示模式: 鲁莽驾驶 ({len(self.filtered_vehicle_ids)} 辆车)")
            self._update_display()
            return
        elif event.key == 'c' or event.key == 'C':
            # 只显示事故驾驶
            self.display_mode = 'accident'
            self._update_filtered_vehicle_ids()
            print(f"显示模式: 事故驾驶 ({len(self.filtered_vehicle_ids)} 辆车)")
            self._update_display()
            return
        
        # 如果没有过滤后的车辆，不处理导航事件
        if not self.filtered_vehicle_ids:
            return
        
        current_vehicle_id = self.filtered_vehicle_ids[self.current_vehicle_idx]
        vehicle_data = self.vehicle_sequences[current_vehicle_id]
        keyframes = vehicle_data['keyframes']
        
        if event.key == 'right':
            # 下一帧（同一车辆）
            self.current_frame_idx = min(self.current_frame_idx + 1, len(keyframes) - 1)
            self._update_display()
        elif event.key == 'left':
            # 上一帧（同一车辆）
            self.current_frame_idx = max(self.current_frame_idx - 1, 0)
            self._update_display()
        elif event.key == 'down':
            # 下一辆车
            self.current_vehicle_idx = min(self.current_vehicle_idx + 1, len(self.filtered_vehicle_ids) - 1)
            self.current_frame_idx = 0
            self._update_display()
        elif event.key == 'up':
            # 上一辆车
            self.current_vehicle_idx = max(self.current_vehicle_idx - 1, 0)
            self.current_frame_idx = 0
            self._update_display()
        elif event.key == 'home':
            # 第一辆车的第一帧
            self.current_vehicle_idx = 0
            self.current_frame_idx = 0
            self._update_display()
        elif event.key == 'end':
            # 最后一辆车的最后一帧
            self.current_vehicle_idx = len(self.filtered_vehicle_ids) - 1
            if self.filtered_vehicle_ids:
                last_vehicle_id = self.filtered_vehicle_ids[-1]
                last_keyframes = self.vehicle_sequences[last_vehicle_id]['keyframes']
                self.current_frame_idx = len(last_keyframes) - 1 if last_keyframes else 0
            self._update_display()
        elif event.key == 'escape':
            # 退出
            plt.close(self.fig)
    
    def _update_display(self):
        """更新显示"""
        if not self.filtered_vehicle_ids:
            # 没有过滤后的车辆，显示空状态
            self.ax_main.clear()
            self.ax_sequence.clear()
            self.ax_info.clear()
            self.ax_vehicle.clear()
            
            self.ax_main.axis('off')
            self.ax_main.text(0.5, 0.5, f'No {self.display_mode} keyframes to display', 
                            horizontalalignment='center', verticalalignment='center',
                            transform=self.ax_main.transAxes, fontsize=14, color='gray')
            
            self.ax_sequence.axis('off')
            self.ax_info.axis('off')
            self.ax_vehicle.axis('off')
            
            # 显示模式信息
            mode_info = f"""
Display Mode: {self.display_mode}
────────────────────────────
• Press 'A' to show All keyframes
• Press 'R' to show only Rash driving
• Press 'C' to show only Accident
• Press 'Esc' to close viewer
"""
            self.ax_info.text(
                0.02, 0.98, mode_info,
                transform=self.ax_info.transAxes,
                fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8)
            )
            
            plt.draw()
            return
        
        current_vehicle_id = self.filtered_vehicle_ids[self.current_vehicle_idx]
        vehicle_data = self.vehicle_sequences[current_vehicle_id]
        keyframes = vehicle_data['keyframes']
        
        if not keyframes:
            return
        
        # 获取当前关键帧
        current_keyframe = keyframes[self.current_frame_idx]
        
        # 清除之前的显示
        self.ax_main.clear()
        self.ax_sequence.clear()
        self.ax_info.clear()
        self.ax_vehicle.clear()
        
        # 显示主图像（当前帧）
        self.ax_main.imshow(current_keyframe['full_frame'])
        self.ax_main.axis('off')
        
        # 在完整帧上绘制边界框
        x1, y1, x2, y2 = current_keyframe['bbox']
        behavior = vehicle_data['behavior']
        
        # 根据行为选择颜色
        if behavior == "rash":
            color = 'orange'
            behavior_text = "Rash Driving"
        else:
            color = 'red'
            behavior_text = "Accident"
        
        # 绘制边界框
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=3,
            edgecolor=color,
            facecolor='none',
            alpha=0.8
        )
        self.ax_main.add_patch(rect)
        
        # 添加标签
        label = f"ID:{current_vehicle_id} {behavior_text}"
        self.ax_main.text(
            x1, y1 - 10, label,
            fontsize=12, color='white',
            bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.8),
            verticalalignment='bottom'
        )
        
        # 设置主图标题
        title = f'Frame {current_keyframe["frame_num"]} - {behavior_text}'
        if self.display_mode != 'all':
            title += f' (Filter: {self.display_mode})'
        self.ax_main.set_title(title, fontsize=14, color=color)
        
        # 显示序列（所有关键帧）
        self.ax_sequence.axis('off')
        self.ax_sequence.set_title(f'Keyframe Sequence ({len(keyframes)} frames)', fontsize=12)
        
        # 显示序列中的所有帧
        num_frames = min(len(keyframes), 5)  # 最多显示5帧
        for i in range(num_frames):
            keyframe = keyframes[i]
            img = keyframe['image']
            if img.size > 0:
                ax_sub = self.ax_sequence.inset_axes([i * 0.2, 0.1, 0.18, 0.8])
                ax_sub.imshow(img)
                ax_sub.axis('off')
                
                # 高亮当前帧
                if i == self.current_frame_idx:
                    for spine in ax_sub.spines.values():
                        spine.set_edgecolor(color)
                        spine.set_linewidth(3)
                
                ax_sub.set_title(f"Frame {keyframe['frame_num']}", fontsize=8)
        
        # 显示信息
        self.ax_info.axis('off')
        
        info_text = f"""
Vehicle Information:
───────────────────
• Behavior: {behavior_text}
• Vehicle ID: {current_vehicle_id}
• Total keyframes: {len(keyframes)}
• Current frame: {self.current_frame_idx + 1} of {len(keyframes)}
• Frame number: {current_keyframe['frame_num']}
• Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(current_keyframe['timestamp']))}
"""
        
        if behavior == "rash":
            info_text += f"• Max speed: {vehicle_data['max_speed']:.1f} pixels/frame\n"
            info_text += f"• Current speed: {current_keyframe['speed']:.1f} pixels/frame\n"
        
        info_text += f"""
Display Mode: {self.display_mode}
────────────────────────────
• Press 'A' to show All keyframes
• Press 'R' to show only Rash driving
• Press 'C' to show only Accident

Navigation:
──────────
• ← / → : Previous/Next frame (same vehicle)
• ↑ / ↓ : Previous/Next vehicle
• Home : First vehicle, first frame
• End : Last vehicle, last frame
• Esc : Close viewer

Statistics:
──────────
• Total vehicles: {len(self.filtered_vehicle_ids)} (filtered)
• All vehicles: {len(self.vehicle_sequences)}
• Rash driving vehicles: {sum(1 for v in self.vehicle_sequences.values() if v['behavior'] == 'rash')}
• Accident vehicles: {sum(1 for v in self.vehicle_sequences.values() if v['behavior'] == 'accident')}
"""
        
        self.ax_info.text(
            0.02, 0.98, info_text,
            transform=self.ax_info.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.8)
        )
        
        # 显示车辆区域（放大）
        vehicle_img = current_keyframe['image']
        if vehicle_img.size > 0:
            self.ax_vehicle.imshow(vehicle_img)
            self.ax_vehicle.axis('off')
            self.ax_vehicle.set_title('Vehicle Region (Enlarged)', fontsize=12)
        
        plt.draw()
    
    def show(self):
        """显示查看器"""
        if not self.filtered_vehicle_ids:
            print("No keyframes to display.")
            return
        
        print(f"Keyframe viewer started. Total vehicles: {len(self.filtered_vehicle_ids)}")
        print("Navigation:")
        print("  • ← / → : Navigate frames within current vehicle")
        print("  • ↑ / ↓ : Switch between vehicles")
        print("  • Home : Go to first vehicle, first frame")
        print("  • End : Go to last vehicle, last frame")
        print("  • Esc : Close viewer")
        print("\nFilter Controls:")
        print("  • Press 'A' to show All keyframes")
        print("  • Press 'R' to show only Rash driving")
        print("  • Press 'C' to show only Accident")
        
        # 初始显示
        self._update_display()
        
        # 显示图形
        plt.show(block=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n意外错误: {e}")
        import traceback
        traceback.print_exc()
