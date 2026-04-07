import copy
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import os
import threading
from queue import Queue
import time
import cv2
import sys

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))  # DETR_BiLSTM目录的父目录
sys.path.append(project_root)

from DETR_BiLSTM.BiLSTM_TRS_MODEL.V2 import BiLSTMTransformer
from collections import defaultdict
import numpy as np
import re
import json

EXTRACT_BILSTM_RAW_DATA_PATH = os.path.join('data', 'V2_BiLSTM_DATA', 'train_data')

class TrafficAccidentDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("交通事故判定自动化检测器")
        self.root.geometry("1400x800")
        
        # 设置窗口图标（如果有的话）
        try:
            self.root.iconbitmap(default='')
        except:
            pass
        
        # 初始化变量
        self.selected_model = tk.StringVar(value="DETRX.pt")
        self.selected_video = tk.StringVar(value="")
        self.is_running = False
        self.current_frame = None
        self.video_cap = None
        
        # GPU检测
        self.use_gpu = self.detect_gpu()
        print(f"GPU检测: {'可用' if self.use_gpu else '不可用'}")
        
        # 线程和队列
        self.image_queue = Queue(maxsize=500)
        self.visual_basic_info_queue = Queue(maxsize=500)
        self.determinate_basic_info_queue = Queue(maxsize=500)
        
        # 模型和检测器
        self.detr_model = None
        self.vehicle_class_ids = None
        self.bilstm_transformer = None
        
        # 历史信息
        self.history_basic_info = []
        self.current_video_name = ""
        self.current_frame_count = 0
        
        # BiLSTM预测结果记录
        self.bilstm_predictions = {}  # track_id -> list of (prediction, confidence, frame_count, frame_data)
        self.high_confidence_frames = {}  # track_id -> (max_confidence, frame_count, frame_data)
        self.abnormal_vehicles = []  # 预测为1的车辆ID列表
        
        # 视频生成相关
        self.processed_frames = []  # 保存所有处理过的帧
        self.output_video_writer = None
        self.video_fps = 0
        self.video_width = 0
        self.video_height = 0
        
        # 创建GUI界面
        self.create_widgets()
        
        # 加载可用模型和视频
        self.load_available_models()
        self.load_available_videos()
        
    def create_widgets(self):
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)
        
        # 左侧控制面板
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", padding="10")
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # 模型选择部分
        model_frame = ttk.LabelFrame(control_frame, text="目标检测模型选择", padding="10")
        model_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(model_frame, text="选择检测模型:").grid(row=0, column=0, sticky=tk.W, pady=5)
        
        self.model_combobox = ttk.Combobox(model_frame, textvariable=self.selected_model, 
                                          state="readonly", width=30)
        self.model_combobox.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(model_frame, text="行为分类模型:").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Label(model_frame, text="best_Bi_LSTM_model.pth (固定)").grid(row=3, column=0, sticky=tk.W, pady=5)
        
        # 视频选择部分
        video_frame = ttk.LabelFrame(control_frame, text="视频选择", padding="10")
        video_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(video_frame, text="选择检测视频:").grid(row=0, column=0, sticky=tk.W, pady=5)
        
        self.video_combobox = ttk.Combobox(video_frame, textvariable=self.selected_video, 
                                          state="readonly", width=30)
        self.video_combobox.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(video_frame, text="浏览...", command=self.browse_video).grid(row=1, column=1, padx=5)
        
        # 控制按钮部分
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.start_button = ttk.Button(button_frame, text="开始检测", command=self.start_detection)
        self.start_button.grid(row=0, column=0, padx=5)
        
        self.stop_button = ttk.Button(button_frame, text="停止检测", command=self.stop_detection, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, padx=5)
        
        # 视频生成按钮
        self.generate_video_button = ttk.Button(button_frame, text="生成检测视频", 
                                               command=self.generate_detection_video, state=tk.NORMAL)
        self.generate_video_button.grid(row=0, column=2, padx=5)
        
        # 状态显示部分
        status_frame = ttk.LabelFrame(control_frame, text="状态信息", padding="10")
        status_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.status_label = ttk.Label(status_frame, text="就绪")
        self.status_label.grid(row=0, column=0, sticky=tk.W, pady=5)
        
        self.fps_label = ttk.Label(status_frame, text="FPS: --")
        self.fps_label.grid(row=1, column=0, sticky=tk.W, pady=5)
        
        self.vehicle_count_label = ttk.Label(status_frame, text="检测车辆: 0")
        self.vehicle_count_label.grid(row=2, column=0, sticky=tk.W, pady=5)
        
        # BiLSTM结果展示部分
        results_frame = ttk.LabelFrame(control_frame, text="BiLSTM预测结果", padding="10")
        results_frame.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # 创建滚动区域
        results_canvas = tk.Canvas(results_frame, height=200)
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=results_canvas.yview)
        self.results_scrollable_frame = ttk.Frame(results_canvas)
        
        self.results_scrollable_frame.bind(
            "<Configure>",
            lambda e: results_canvas.configure(scrollregion=results_canvas.bbox("all"))
        )
        
        results_canvas.create_window((0, 0), window=self.results_scrollable_frame, anchor="nw")
        results_canvas.configure(yscrollcommand=scrollbar.set)
        
        results_canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # 配置网格权重
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        control_frame.rowconfigure(4, weight=1)
        
        # 结果标签
        self.results_label = ttk.Label(self.results_scrollable_frame, text="检测结束后显示BiLSTM预测结果")
        self.results_label.grid(row=0, column=0, sticky=tk.W, pady=5)
        
        # 图片显示区域
        self.result_images_frame = ttk.Frame(self.results_scrollable_frame)
        self.result_images_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        
        self.result_image_labels = []
        
        # 右侧视频显示面板
        video_display_frame = ttk.LabelFrame(main_frame, text="检测视频显示", padding="10")
        video_display_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 创建视频显示画布
        self.video_canvas = tk.Canvas(video_display_frame, width=960, height=720, bg="black")
        self.video_canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置视频显示框架的网格权重
        video_display_frame.columnconfigure(0, weight=1)
        video_display_frame.rowconfigure(0, weight=1)
        
    def load_available_models(self):
        """加载可用的目标检测模型"""
        # 使用相对于当前文件的路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(os.path.dirname(current_dir), 'tempmodel')
        
        print(f"[DEBUG] 加载模型文件，模型目录: {model_dir}")
        print(f"[DEBUG] 模型目录存在: {os.path.exists(model_dir)}")
        
        available_models = []
        
        if os.path.exists(model_dir):
            for file in os.listdir(model_dir):
                if file.endswith('.pt'):
                    available_models.append(file)
                    print(f"[DEBUG] 找到模型文件: {file}")
        
        # 默认排序：DETRX.pt 优先
        if 'DETRX.pt' in available_models:
            available_models.remove('DETRX.pt')
            available_models.insert(0, 'DETRX.pt')
        
        self.model_combobox['values'] = available_models
        
        if not available_models:
            print(f"[WARNING] 未找到任何模型文件！模型目录: {model_dir}")
            messagebox.showwarning("警告", "未找到任何模型文件！")
        else:
            print(f"[DEBUG] 加载了 {len(available_models)} 个模型文件")
    
    def load_available_videos(self):
        """加载可用的视频文件"""
        # 使用相对于当前文件的路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        video_dir = os.path.join(os.path.dirname(current_dir), 'test_videos')
        
        print(f"[DEBUG] 加载视频文件，视频目录: {video_dir}")
        print(f"[DEBUG] 视频目录存在: {os.path.exists(video_dir)}")
        
        available_videos = []
        
        if os.path.exists(video_dir):
            for file in os.listdir(video_dir):
                if file.lower().endswith(('.mp4', '.mov', '.avi', '.mkv')):
                    available_videos.append(file)
                    print(f"[DEBUG] 找到视频文件: {file}")
        
        # 按数字排序
        def extract_number(filename):
            match = re.search(r'v(\d+)', filename)
            if match:
                return int(match.group(1))
            return 0
        
        available_videos.sort(key=extract_number)
        self.video_combobox['values'] = available_videos
        
        if available_videos:
            self.selected_video.set(available_videos[0])
        
        if not available_videos:
            print(f"[WARNING] 未找到任何视频文件！视频目录: {video_dir}")
            messagebox.showwarning("警告", "未找到任何视频文件！")
        else:
            print(f"[DEBUG] 加载了 {len(available_videos)} 个视频文件")
    
    def browse_video(self):
        """浏览选择视频文件"""
        file_path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4 *.mov *.avi *.mkv"), ("所有文件", "*.*")]
        )
        
        if file_path:
            # 只显示文件名，不显示完整路径
            filename = os.path.basename(file_path)
            self.selected_video.set(filename)
            
            # 复制到test_videos目录（可选）
            current_dir = os.path.dirname(os.path.abspath(__file__))
            target_dir = os.path.join(os.path.dirname(current_dir), 'test_videos')
            if not os.path.exists(target_dir):
                os.makedirs(target_dir)
            
            target_path = os.path.join(target_dir, filename)
            if not os.path.exists(target_path):
                try:
                    import shutil
                    shutil.copy2(file_path, target_path)
                    self.load_available_videos()  # 重新加载视频列表
                except Exception as e:
                    print(f"复制视频文件失败: {e}")
    
    def start_detection(self):
        """开始检测"""
        if not self.selected_model.get():
            messagebox.showwarning("警告", "请选择目标检测模型！")
            return
        
        if not self.selected_video.get():
            messagebox.showwarning("警告", "请选择检测视频！")
            return
        
        # 更新状态
        self.is_running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.status_label.config(text="检测中...")
        
        # 清空队列和历史
        self.clear_queues()
        self.history_basic_info = []
        self.current_video_name = self.selected_video.get()
        self.current_frame_count = 0
        
        # 清空BiLSTM结果记录
        self.bilstm_predictions = {}
        self.high_confidence_frames = {}
        self.abnormal_vehicles = []
        
        # 清空视频生成相关
        self.processed_frames = []
        if self.output_video_writer:
            self.output_video_writer.release()
            self.output_video_writer = None
        
        # 清空结果显示区域
        self.results_label.config(text="检测中...")
        for label in self.result_image_labels:
            label.destroy()
        self.result_image_labels = []
        
        # 禁用视频生成按钮
        self.generate_video_button.config(state=tk.DISABLED)
        
        # 加载模型
        try:
            model_path = os.path.join('..', '..', 'tempmodel', self.selected_model.get())
            self.detr_model, self.vehicle_class_ids = self.load_detr_model(model_path)
            
            # 加载BiLSTM模型
            self.bilstm_transformer = BiLSTMTransformer()
            
            # 启动线程
            self.start_threads()
            
            # 开始更新视频显示
            self.update_video_display()
            
        except Exception as e:
            messagebox.showerror("错误", f"加载模型失败: {str(e)}")
            self.stop_detection()
    
    def stop_detection(self):
        """停止检测"""
        self.is_running = False
        
        # 停止视频捕获
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
        
        # 更新按钮状态
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_label.config(text="已停止")
        
        # 显示BiLSTM预测结果
        self.display_bilstm_results()
        
        # 启用视频生成按钮
        self.generate_video_button.config(state=tk.NORMAL)
        
        # 提示用户
        messagebox.showinfo("检测完成", "检测已完成！\n\n点击'生成检测视频'按钮生成带有检测框和accident标注的视频。")
    
    def detect_gpu(self):
        """检测GPU是否可用"""
        try:
            import torch
            if torch.cuda.is_available():
                print(f"GPU可用: {torch.cuda.get_device_name(0)}")
                print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
                return True
            else:
                print("GPU不可用，将使用CPU")
                return False
        except Exception as e:
            print(f"GPU检测失败: {e}")
            return False
    
    def clear_queues(self):
        """清空所有队列"""
        while not self.image_queue.empty():
            try:
                self.image_queue.get_nowait()
            except:
                pass
        
        while not self.visual_basic_info_queue.empty():
            try:
                self.visual_basic_info_queue.get_nowait()
            except:
                pass
        
        while not self.determinate_basic_info_queue.empty():
            try:
                self.determinate_basic_info_queue.get_nowait()
            except:
                pass
    
    def load_detr_model(self, model_path):
        """加载DETR模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 根据GPU可用性选择设备
        if self.use_gpu:
            model = YOLO(model_path).to('cuda')
            print(f"已加载模型到GPU: {model_path}")
        else:
            model = YOLO(model_path)
            print(f"已加载模型到CPU: {model_path}")
        
        vehicle_class_ids = self.get_vehicle_class_ids(model)
        print(f"追踪车辆类别: {vehicle_class_ids}")
        
        return model, vehicle_class_ids
    
    def get_vehicle_class_ids(self, model):
        """获取车辆类别的ID"""
        vehicle_ids = []
        vehicle_classes = ['car', 'bus', 'truck']
        
        for vehicle_class in vehicle_classes:
            for idx, name in model.names.items():
                if vehicle_class in name.lower():
                    vehicle_ids.append(idx)
        
        return vehicle_ids
    
    def start_threads(self):
        """启动处理线程"""
        # 视频推理线程
        self.inference_thread = threading.Thread(
            target=self.vision_inference_thread,
            daemon=True
        )
        
        # 可视化线程
        self.visualization_thread = threading.Thread(
            target=self.visual_track_result_thread,
            daemon=True
        )
        
        # 行为判定线程
        self.behavior_thread = threading.Thread(
            target=self.determinate_vehicle_behavior_thread,
            daemon=True
        )
        
        # 启动线程
        self.inference_thread.start()
        time.sleep(1)
        self.visualization_thread.start()
        time.sleep(1)
        self.behavior_thread.start()
    
    def vision_inference_thread(self):
        """视频推理线程"""
        video_path = os.path.join('..', 'test_videos', self.current_video_name)
        
        if not os.path.exists(video_path):
            print(f"视频文件不存在: {video_path}")
            return
        
        # 打开视频
        self.video_cap = cv2.VideoCapture(video_path)
        self.video_fps = self.video_cap.get(cv2.CAP_PROP_FPS)
        self.video_width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = 0
        
        print(f"开始处理视频: {self.current_video_name}")
        print(f"视频FPS: {self.video_fps}")
        print(f"视频尺寸: {self.video_width}x{self.video_height}")
        
        while self.is_running and self.video_cap.isOpened():
            ret, frame = self.video_cap.read()
            
            if not ret:
                break
            
            frame_count += 1
            self.current_frame_count = frame_count
            
            # 进行推理，根据GPU可用性设置half参数
            results = self.detr_model.track(
                source=frame,
                conf=0.2,
                iou=0.45,
                classes=self.vehicle_class_ids,
                persist=True,
                tracker="botsort.yaml",
                verbose=False,
                half=self.use_gpu  # GPU可用时启用半精度推理
            )
            
            # 将图像放入队列
            if not self.image_queue.full():
                self.image_queue.put(frame.copy())
            
            # 处理检测结果
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes.cpu().numpy()
                    
                    if hasattr(boxes, 'id') and boxes.id is not None:
                        for box in boxes:
                            # 获取类别信息
                            cls_id = int(box.cls[0])
                            class_name = self.detr_model.names[cls_id]
                            confidence = float(box.conf[0])
                            
                            # 获取边界框坐标
                            x1, y1, x2, y2 = box.xyxy[0]
                            
                            # 获取追踪ID
                            track_id = int(box.id[0])
                            
                            # 放入队列
                            info_tuple = (self.current_video_name, class_name, track_id, 
                                         float(x1), float(y1), float(x2), float(y2), 
                                         confidence, frame_count)
                            
                            if not self.visual_basic_info_queue.full():
                                self.visual_basic_info_queue.put(info_tuple)
                            
                            if not self.determinate_basic_info_queue.full():
                                self.determinate_basic_info_queue.put(info_tuple + (frame.shape[1], frame.shape[0]))
            
            # 处理当前帧（绘制检测框和轨迹）
            processed_frame = self.draw_detections_with_trajectories(
                frame, 
                self.history_basic_info,
                history_points=20,
                current_video_name=self.current_video_name,
                current_frame_count=frame_count
            )
            
            # 保存处理过的帧
            self.processed_frames.append(processed_frame.copy())
            
            # 控制处理速度（不延迟，快速处理）
            # time.sleep(1.0 / self.video_fps if self.video_fps > 0 else 0.033)
        
        # 视频处理完成
        if self.video_cap:
            self.video_cap.release()
        
        print(f"视频处理完成: {self.current_video_name}")
    
    def visual_track_result_thread(self):
        """可视化线程"""
        while self.is_running:
            # 从队列获取信息
            while not self.visual_basic_info_queue.empty():
                info = self.visual_basic_info_queue.get()
                self.history_basic_info.append(copy.deepcopy(info))
            
            # 限制历史信息长度
            if len(self.history_basic_info) > 1000:
                self.history_basic_info = self.history_basic_info[-1000:]
            
            time.sleep(0.01)
    
    def determinate_vehicle_behavior_thread(self):
        """行为判定线程"""
        while self.is_running:
            # 从队列获取信息并传递给BiLSTM模型
            while not self.determinate_basic_info_queue.empty():
                info = self.determinate_basic_info_queue.get()
                if self.bilstm_transformer:
                    self.bilstm_transformer.get_basic_info(info)
            
            # 进行行为判定
            if self.bilstm_transformer and self.is_running:
                try:
                    # 只进行数据预处理，不调用基于简单规则的方法
                    self.bilstm_transformer.data_preprocess_preparation()
                    # 直接捕获BiLSTM预测结果，不显示基于简单规则的结果
                    self.capture_bilstm_predictions()
                except Exception as e:
                    # 不显示错误信息，避免干扰输出
                    pass
            
            time.sleep(0.1)
    
    def capture_bilstm_predictions(self):
        """捕获BiLSTM预测结果"""
        # 这里我们需要修改BiLSTMTransformer类来暴露预测结果
        # 由于不能直接修改V2.py，我们通过重定向stdout来捕获输出
        import io
        import sys
        
        # 创建字符串IO对象来捕获输出
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        
        try:
            # 调用BiLSTM的机器学习预测方法
            self.bilstm_transformer.determine_behavior_machine_learning()
            
            # 获取输出
            output = sys.stdout.getvalue()
        finally:
            # 恢复stdout
            sys.stdout = old_stdout
        
        # 只显示BiLSTM的预测结果，不显示基于简单规则的结果
        # 解析输出，提取预测结果
        lines = output.strip().split('\n')
        for line in lines:
            if "track id 为:" in line and "当前BiLSTM模型预测的行为是:" in line:
                # 解析行：基于神经网络模型的方式--------------------------- track id 为: 1, 当前BiLSTM模型预测的行为是: 1, 置信度是: 0.9567
                parts = line.split(',')
                if len(parts) >= 3:
                    try:
                        # 提取track id
                        track_id_part = parts[0].split('track id 为:')[1].strip()
                        track_id = int(track_id_part)
                        
                        # 提取预测结果
                        prediction_part = parts[1].split('当前BiLSTM模型预测的行为是:')[1].strip()
                        prediction = int(prediction_part)
                        
                        # 提取置信度
                        confidence_part = parts[2].split('置信度是:')[1].strip()
                        confidence = float(confidence_part)
                        
                        # 记录预测结果
                        if track_id not in self.bilstm_predictions:
                            self.bilstm_predictions[track_id] = []
                        
                        self.bilstm_predictions[track_id].append({
                            'prediction': prediction,
                            'confidence': confidence,
                            'frame_count': self.current_frame_count
                        })
                        
                        # 如果是预测为1（异常行为）且置信度更高，更新最高置信度帧
                        if prediction == 1:
                            if track_id not in self.high_confidence_frames or confidence > self.high_confidence_frames[track_id]['confidence']:
                                # 尝试获取当前帧
                                current_frame = self.get_current_frame_for_track(track_id)
                                if current_frame is not None:
                                    self.high_confidence_frames[track_id] = {
                                        'confidence': confidence,
                                        'frame_count': self.current_frame_count,
                                        'frame_data': current_frame
                                    }
                            
                            # 添加到异常车辆列表（去重）
                            if track_id not in self.abnormal_vehicles:
                                self.abnormal_vehicles.append(track_id)
                                
                        # 只输出BiLSTM预测结果
                        print(f"BiLSTM预测: ID={track_id}, 行为={prediction}, 置信度={confidence:.4f}")
                    except (ValueError, IndexError) as e:
                        # 不显示解析错误，避免干扰输出
                        pass
    
    def get_current_frame_for_track(self, track_id):
        """获取指定track_id的当前帧"""
        # 从图像队列中获取最新帧
        latest_frame = None
        while not self.image_queue.empty():
            latest_frame = self.image_queue.get()
        
        if latest_frame is not None:
            # 绘制该车辆的检测框
            for info in self.history_basic_info:
                if len(info) >= 9 and info[2] == track_id and info[0] == self.current_video_name:
                    # 找到该车辆的信息，绘制检测框
                    video_name, class_name, track_id_info, x1, y1, x2, y2, conf, frame_count = info[:9]
                    
                    # 创建副本并绘制该车辆的检测框
                    frame_copy = latest_frame.copy()
                    color = (0, 255, 0)  # 绿色
                    
                    # 绘制边界框
                    cv2.rectangle(frame_copy, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    
                    # 绘制标签
                    label = f"ID:{track_id} {class_name} {conf:.2f}"
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.7
                    thickness = 2
                    
                    # 获取文本大小
                    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                    
                    # 创建文本背景
                    text_bg_top_left = (int(x1), max(0, int(y1) - text_height - 10))
                    text_bg_bottom_right = (int(x1) + text_width + 10, int(y1))
                    
                    # 绘制半透明背景
                    overlay = frame_copy.copy()
                    cv2.rectangle(overlay, text_bg_top_left, text_bg_bottom_right, color, -1)
                    cv2.addWeighted(overlay, 0.6, frame_copy, 0.4, 0, frame_copy)
                    
                    # 绘制文本
                    text_pos = (int(x1) + 5, int(y1) - 5)
                    cv2.putText(frame_copy, label, text_pos, font, font_scale, (255, 255, 255), thickness)
                    
                    return frame_copy
        
        return None
    
    def display_bilstm_results(self):
        """显示BiLSTM预测结果"""
        if not self.abnormal_vehicles:
            self.results_label.config(text="未检测到异常行为车辆 (预测为1)")
            return
        
        # 更新结果标签
        result_text = f"检测到 {len(self.abnormal_vehicles)} 辆异常行为车辆:\n"
        for i, track_id in enumerate(self.abnormal_vehicles):
            if track_id in self.high_confidence_frames:
                conf = self.high_confidence_frames[track_id]['confidence']
                frame_num = self.high_confidence_frames[track_id]['frame_count']
                result_text += f"车辆ID: {track_id}, 最高置信度: {conf:.4f}, 帧号: {frame_num}\n"
        
        self.results_label.config(text=result_text)
        
        # 显示图片
        row = 0
        col = 0
        max_cols = 2  # 每行最多显示2张图片
        
        for track_id in self.abnormal_vehicles:
            if track_id in self.high_confidence_frames and self.high_confidence_frames[track_id]['frame_data'] is not None:
                frame_data = self.high_confidence_frames[track_id]['frame_data']
                confidence = self.high_confidence_frames[track_id]['confidence']
                frame_count = self.high_confidence_frames[track_id]['frame_count']
                
                # 转换为PhotoImage
                rgb_frame = cv2.cvtColor(frame_data, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                
                # 调整图片大小
                img = img.resize((200, 150), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(image=img)
                
                # 创建标签框架
                frame_label = ttk.LabelFrame(self.result_images_frame, text=f"ID:{track_id}")
                frame_label.grid(row=row, column=col, padx=5, pady=5, sticky=(tk.W, tk.E))
                
                # 创建图片标签
                img_label = ttk.Label(frame_label, image=photo)
                img_label.image = photo  # 保持引用
                img_label.grid(row=0, column=0, padx=5, pady=5)
                
                # 创建信息标签
                info_label = ttk.Label(frame_label, text=f"置信度: {confidence:.4f}\n帧号: {frame_count}")
                info_label.grid(row=1, column=0, padx=5, pady=5)
                
                self.result_image_labels.append(frame_label)
                
                # 更新行列位置
                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1
    
    def update_video_display(self):
        """更新视频显示"""
        if not self.is_running:
            # 如果没有运行，安排下一次检查
            self.root.after(100, self.update_video_display)
            return
        
        try:
            # 显示处理进度
            if self.processed_frames:
                # 显示最新处理过的帧
                latest_frame = self.processed_frames[-1]
                
                # 转换为PhotoImage
                rgb_frame = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                
                # 调整图像大小以适应画布
                canvas_width = self.video_canvas.winfo_width()
                canvas_height = self.video_canvas.winfo_height()
                
                if canvas_width > 1 and canvas_height > 1:
                    img = img.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
                
                self.photo = ImageTk.PhotoImage(image=img)
                
                # 更新画布
                self.video_canvas.delete("all")
                self.video_canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
                
                # 更新状态信息
                vehicle_count = len(set([info[2] for info in self.history_basic_info 
                                       if info[0] == self.current_video_name]))
                self.vehicle_count_label.config(text=f"检测车辆: {vehicle_count}")
                
                # 更新进度信息
                progress = len(self.processed_frames)
                self.status_label.config(text=f"检测中... 已处理 {progress} 帧")
            
            # 安排下一次更新
            self.root.after(100, self.update_video_display)
            
        except Exception as e:
            print(f"更新视频显示错误: {e}")
            # 安排下一次更新
            self.root.after(100, self.update_video_display)
    
    def draw_detections_with_trajectories(self, image_data, history_basic_info,
                                          history_points=20,
                                          current_video_name=None,
                                          current_frame_count=None):
        """
        在图像上绘制车辆检测框、追踪ID、历史轨迹和当前位置
        这是从原始函数改编的版本，用于GUI显示
        """
        # 创建一个原图像的副本，避免修改原图像
        img = image_data.copy()
        
        if isinstance(image_data, np.ndarray):
            height, width = img.shape[:2]
        else:
            height, width = 1920, 1080  # 默认值
        
        # 按追踪ID组织历史数据
        track_history = defaultdict(list)
        
        # 筛选并组织数据
        for info in history_basic_info:
            if len(info) < 9:  # 确保信息完整
                continue
                
            video_name, class_name, track_id, x1, y1, x2, y2, conf, frame_count = info[:9]
            
            # 如果指定了视频名称，只处理该视频的数据
            if current_video_name is not None and video_name != current_video_name:
                continue
            
            # 如果指定了帧计数，只处理该帧及之前的数据
            if current_frame_count is not None and frame_count > current_frame_count:
                continue
            
            # 计算边界框中心点
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # 存储到对应追踪ID的历史中
            track_history[track_id].append({
                'frame_count': frame_count,
                'center': (center_x, center_y),
                'bbox': (x1, y1, x2, y2),
                'class_name': class_name,
                'confidence': conf
            })
        
        # 为每个追踪ID分配一个颜色
        colors = {}
        track_ids = list(track_history.keys())
        for i, track_id in enumerate(track_ids):
            hue = int(180 * i / max(1, len(track_ids)))  # 0-180的色调值
            colors[track_id] = tuple(map(int, cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]))
        
        # 绘制每个追踪ID的轨迹和当前检测框
        for track_id, history in track_history.items():
            if not history:
                continue
            
            # 按帧数排序
            history.sort(key=lambda x: x['frame_count'])
            
            # 获取最近的历史点
            recent_history = history[-history_points:] if len(history) > history_points else history
            
            if not recent_history:
                continue
                
            # 获取当前帧的信息（假设最后一个是最新的）
            current_info = recent_history[-1]
            
            # 获取颜色
            color = colors[track_id]
            
            # 1. 绘制历史轨迹点
            for i, point_info in enumerate(recent_history):
                center_x, center_y = point_info['center']
                pt = (int(center_x), int(center_y))
                
                # 根据点的远近调整大小和透明度
                alpha = 0.3 + 0.7 * (i / max(1, len(recent_history) - 1))
                radius = max(1, int(3 * alpha))
                
                # 创建带透明度的点
                overlay = img.copy()
                cv2.circle(overlay, pt, radius, color, -1)
                cv2.addWeighted(overlay, alpha * 0.5, img, 1 - alpha * 0.5, 0, img)
            
            # 2. 绘制当前帧的边界框
            x1, y1, x2, y2 = current_info['bbox']
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # 绘制边界框
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # 3. 绘制当前中心点
            current_center_x, current_center_y = current_info['center']
            current_center = (int(current_center_x), int(current_center_y))
            cv2.circle(img, current_center, 8, color, -1)
            cv2.circle(img, current_center, 8, (255, 255, 255), 2)
            
            # 4. 绘制ID和类别标签
            label = f"ID:{track_id} {current_info['class_name']}"
            confidence = current_info['confidence']
            if confidence is not None:
                label += f" {confidence:.2f}"
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            
            # 获取文本大小
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            # 创建文本背景
            text_bg_top_left = (x1, max(0, y1 - text_height - 10))
            text_bg_bottom_right = (x1 + text_width + 10, y1)
            
            # 绘制半透明背景
            overlay = img.copy()
            cv2.rectangle(overlay, text_bg_top_left, text_bg_bottom_right, color, -1)
            cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
            
            # 绘制文本
            text_pos = (x1 + 5, y1 - 5)
            cv2.putText(img, label, text_pos, font, font_scale, (255, 255, 255), thickness)
            
            # 5. 绘制从历史点到当前点的轨迹线
            if len(recent_history) > 1:
                points = [tuple(map(int, info['center'])) for info in recent_history]
                for i in range(1, len(points)):
                    cv2.line(img, points[i - 1], points[i], color, 2)
        
        # 6. 在图像左上角添加统计信息
        stats_text = f"Vehicles: {len(track_ids)}"
        cv2.putText(img, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 7. 在事故车辆上标注"accident"
        for track_id in track_ids:
            if track_id in self.abnormal_vehicles:
                # 找到该车辆的当前信息
                for info in history_basic_info:
                    if len(info) >= 9 and info[2] == track_id and info[0] == current_video_name:
                        if current_frame_count is not None and info[8] == current_frame_count:
                            # 获取边界框坐标
                            x1, y1, x2, y2 = info[3:7]
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                            
                            # 在边界框上方标注"ACCIDENT"
                            accident_text = "ACCIDENT"
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 0.8
                            thickness = 2
                            
                            # 获取文本大小
                            (text_width, text_height), baseline = cv2.getTextSize(accident_text, font, font_scale, thickness)
                            
                            # 计算标注位置（在边界框上方）
                            text_x = x1
                            text_y = max(0, y1 - text_height - 20)
                            
                            # 绘制红色背景
                            cv2.rectangle(img, (text_x, text_y), 
                                         (text_x + text_width + 10, text_y + text_height + 10), 
                                         (0, 0, 255), -1)
                            
                            # 绘制白色文本
                            cv2.putText(img, accident_text, (text_x + 5, text_y + text_height + 5), 
                                       font, font_scale, (255, 255, 255), thickness)
                            break
        
        return img
    
    def generate_detection_video(self):
        """生成检测视频（直接处理视频并生成结果）"""
        if not self.selected_model.get():
            messagebox.showwarning("警告", "请选择目标检测模型！")
            return
        
        if not self.selected_video.get():
            messagebox.showwarning("警告", "请选择检测视频！")
            return
        
        # 选择输出文件路径
        output_path = filedialog.asksaveasfilename(
            title="保存检测视频",
            defaultextension=".mp4",
            filetypes=[("MP4视频", "*.mp4"), ("所有文件", "*.*")]
        )
        
        if not output_path:
            return
        
        # 更新状态
        self.is_running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.DISABLED)
        self.generate_video_button.config(state=tk.DISABLED)
        self.status_label.config(text="视频检测中请稍后...")
        
        # 清空队列和历史
        self.clear_queues()
        self.history_basic_info = []
        self.current_video_name = self.selected_video.get()
        self.current_frame_count = 0
        
        # 清空BiLSTM结果记录
        self.bilstm_predictions = {}
        self.high_confidence_frames = {}
        self.abnormal_vehicles = []
        
        # 清空视频生成相关
        self.processed_frames = []
        if self.output_video_writer:
            self.output_video_writer.release()
            self.output_video_writer = None
        
        # 清空结果显示区域
        self.results_label.config(text="视频检测中...")
        for label in self.result_image_labels:
            label.destroy()
        self.result_image_labels = []
        
        # 在视频显示区域显示"视频检测中请稍后"
        self.video_canvas.delete("all")
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        
        # 如果画布尺寸为1，使用默认尺寸
        if canvas_width <= 1 or canvas_height <= 1:
            canvas_width = 960
            canvas_height = 720
        
        # 创建黑色背景
        self.video_canvas.create_rectangle(0, 0, canvas_width, canvas_height, fill="black", outline="")
        
        # 显示"视频检测中请稍后"文本
        self.video_canvas.create_text(
            canvas_width // 2,
            canvas_height // 2,
            text="视频检测中请稍后...",
            font=("Arial", 24, "bold"),
            fill="white",
            anchor="center"
        )
        
        # 显示进度信息
        self.video_canvas.create_text(
            canvas_width // 2,
            canvas_height // 2 + 40,
            text="正在处理视频，请稍候...",
            font=("Arial", 16),
            fill="lightblue",
            anchor="center"
        )
        
        # 强制更新UI
        self.root.update()
        
        # 启动视频处理线程
        threading.Thread(target=self.process_video_and_generate, args=(output_path,), daemon=True).start()
    
    def process_video_and_generate(self, output_path):
        """处理视频并生成检测视频"""
        try:
            # 加载模型
            model_path = os.path.join('..', '..', 'tempmodel', self.selected_model.get())
            self.detr_model, self.vehicle_class_ids = self.load_detr_model(model_path)
            
            # 加载BiLSTM模型
            self.bilstm_transformer = BiLSTMTransformer()
            
            # 打开视频
            video_path = os.path.join('..', 'test_videos', self.current_video_name)
            
            if not os.path.exists(video_path):
                self.root.after(0, lambda: messagebox.showerror("错误", f"视频文件不存在: {video_path}"))
                self.reset_ui_state()
                return
            
            self.video_cap = cv2.VideoCapture(video_path)
            self.video_fps = self.video_cap.get(cv2.CAP_PROP_FPS)
            self.video_width = int(self.video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(self.video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, self.video_fps, 
                                 (self.video_width, self.video_height))
            
            frame_count = 0
            total_frames = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            print(f"开始处理视频: {self.current_video_name}")
            print(f"视频FPS: {self.video_fps}")
            print(f"视频尺寸: {self.video_width}x{self.video_height}")
            print(f"总帧数: {total_frames}")
            
            # 启动行为判定线程
            self.behavior_thread = threading.Thread(
                target=self.determinate_vehicle_behavior_thread,
                daemon=True
            )
            self.behavior_thread.start()
            
            # 处理视频帧
            while self.is_running and self.video_cap.isOpened():
                ret, frame = self.video_cap.read()
                
                if not ret:
                    break
                
                frame_count += 1
                self.current_frame_count = frame_count
                
                # 更新状态
                self.root.after(0, lambda fc=frame_count, tf=total_frames: 
                    self.status_label.config(text=f"视频检测中请稍后... ({fc}/{tf} 帧)"))
                
                # 进行推理，根据GPU可用性设置half参数
                results = self.detr_model.track(
                    source=frame,
                    conf=0.2,
                    iou=0.45,
                    classes=self.vehicle_class_ids,
                    persist=True,
                    tracker="botsort.yaml",
                    verbose=False,
                    half=self.use_gpu  # GPU可用时启用半精度推理
                )
                
                # 将图像放入队列
                if not self.image_queue.full():
                    self.image_queue.put(frame.copy())
                
                # 处理检测结果
                for result in results:
                    if hasattr(result, 'boxes') and result.boxes is not None:
                        boxes = result.boxes.cpu().numpy()
                        
                        if hasattr(boxes, 'id') and boxes.id is not None:
                            for box in boxes:
                                # 获取类别信息
                                cls_id = int(box.cls[0])
                                class_name = self.detr_model.names[cls_id]
                                confidence = float(box.conf[0])
                                
                                # 获取边界框坐标
                                x1, y1, x2, y2 = box.xyxy[0]
                                
                                # 获取追踪ID
                                track_id = int(box.id[0])
                                
                                # 放入队列
                                info_tuple = (self.current_video_name, class_name, track_id, 
                                             float(x1), float(y1), float(x2), float(y2), 
                                             confidence, frame_count)
                                
                                if not self.visual_basic_info_queue.full():
                                    self.visual_basic_info_queue.put(info_tuple)
                                
                                if not self.determinate_basic_info_queue.full():
                                    self.determinate_basic_info_queue.put(info_tuple + (frame.shape[1], frame.shape[0]))
                
                # 更新历史信息
                while not self.visual_basic_info_queue.empty():
                    info = self.visual_basic_info_queue.get()
                    self.history_basic_info.append(copy.deepcopy(info))
                
                # 限制历史信息长度
                if len(self.history_basic_info) > 1000:
                    self.history_basic_info = self.history_basic_info[-1000:]
                
                # 捕获BiLSTM预测结果（在绘制帧之前）
                if self.bilstm_transformer and self.is_running:
                    try:
                        self.bilstm_transformer.data_preprocess_preparation()
                        self.capture_bilstm_predictions()
                    except Exception as e:
                        pass
                
                # 处理当前帧（绘制检测框和轨迹）
                processed_frame = self.draw_detections_with_trajectories(
                    frame, 
                    self.history_basic_info,
                    history_points=20,
                    current_video_name=self.current_video_name,
                    current_frame_count=frame_count
                )
                
                # 保存处理过的帧
                self.processed_frames.append(processed_frame.copy())
                
                # 写入视频
                out.write(processed_frame)
            
            # 视频处理完成
            if self.video_cap:
                self.video_cap.release()
            
            out.release()
            
            # 显示BiLSTM预测结果
            self.root.after(0, self.display_bilstm_results)
            
            # 更新UI状态
            self.root.after(0, lambda: self.status_label.config(text="检测完成！"))
            self.root.after(0, lambda: messagebox.showinfo("完成", f"检测视频已生成！\n\n保存路径: {output_path}"))
            
            # 重置UI状态
            self.root.after(0, self.reset_ui_state)
            
            print(f"视频处理完成: {self.current_video_name}")
            print(f"已保存到: {output_path}")
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("错误", f"处理视频失败: {str(e)}"))
            self.root.after(0, self.reset_ui_state)
            print(f"处理视频失败: {e}")
    
    def reset_ui_state(self):
        """重置UI状态"""
        self.is_running = False
        
        # 停止视频捕获
        if self.video_cap:
            self.video_cap.release()
            self.video_cap = None
        
        # 更新按钮状态
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.generate_video_button.config(state=tk.NORMAL)
        
        # 清空视频显示区域
        self.video_canvas.delete("all")


def main():
    """主函数"""
    root = tk.Tk()
    
    # 设置窗口样式
    style = ttk.Style()
    style.theme_use('clam')  # 使用clam主题，看起来更现代
    
    app = TrafficAccidentDetectorGUI(root)
    
    # 处理窗口关闭事件
    def on_closing():
        if app.is_running:
            if messagebox.askokcancel("退出", "检测正在运行，确定要退出吗？"):
                app.stop_detection()
                root.destroy()
        else:
            root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    # 启动主循环
    root.mainloop()


if __name__ == '__main__':
    main()
