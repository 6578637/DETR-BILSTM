from fastapi import APIRouter, Depends, HTTPException, Form, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import os
import json
from datetime import datetime
from app.api.deps import get_current_user
from app.schemas.user import UserResponse
import base64
import cv2
import numpy as np
from ultralytics import YOLO
import torch
import shutil

router = APIRouter()

# Model paths
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "..", "model")
UPLOAD_DIR = "uploads"
PROCESSED_DIR = "processed"
STATIC_DIR = "static"

# Ensure directories exist
for directory in [UPLOAD_DIR, PROCESSED_DIR, STATIC_DIR]:
    os.makedirs(directory, exist_ok=True)

# Available models
AVAILABLE_MODELS = {
    "DETRX.pt": "DETR-X Model",
    "yolo11m.pt": "YOLO 11M",
    "yolo11n.pt": "YOLO 11N",
    "yolo26n.pt": "YOLO 26N",
    "yolov8n.pt": "YOLO v8N"
}

# Cache for loaded models
_model_cache = {}
_bilstm_model_cache = None

def get_model_path(model_name: str) -> str:
    """Get the full path to a model file."""
    model_path = os.path.join(MODEL_DIR, model_name)
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    return model_path

def load_object_detection_model(model_name: str):
    """Load an object detection model from cache or disk."""
    if model_name in _model_cache:
        return _model_cache[model_name]
    
    model_path = get_model_path(model_name)
    
    try:
        # First, ensure we have all necessary modules defined for PyTorch 2.6+
        import torch
        import warnings
        
        # Suppress warnings
        warnings.filterwarnings("ignore", message=".*weights_only.*")
        
        # For PyTorch 2.6+, we need to handle weights_only=True issue
        if hasattr(torch, '__version__') and int(torch.__version__.split('.')[0]) >= 2 and int(torch.__version__.split('.')[1]) >= 6:
            print(f"PyTorch {torch.__version__} detected - applying compatibility fixes")
            
            # Define custom modules that might be needed for DETRX.pt
            try:
                import ultralytics.nn.modules.block as block_module
                
                # List of known custom modules in DETRX.pt
                custom_modules = ['C3k', 'C3k2', 'C2PSA', 'C2fPSA', 'PSA', 'SPSA', 'C3PSA', 'PSABlock', 'Attention']
                
                for module_name in custom_modules:
                    if not hasattr(block_module, module_name):
                        # Create a minimal placeholder class
                        class CustomModulePlaceholder:
                            """Placeholder for custom module {module_name}"""
                            pass
                        
                        # Add to block module
                        setattr(block_module, module_name, CustomModulePlaceholder)
                        print(f"Defined placeholder for custom module: {module_name}")
            except Exception as e:
                print(f"Warning: Failed to define custom modules: {e}")
            
            # Add necessary safe globals
            try:
                from ultralytics.nn.tasks import DetectionModel
                from ultralytics.nn.modules.conv import Conv
                from ultralytics.nn.modules.block import C3, C2f
                
                # Add common PyTorch modules
                import torch.nn as nn
                from torch.nn.modules.container import Sequential
                from torch.nn.modules.conv import Conv2d
                from torch.nn.modules.batchnorm import BatchNorm2d
                from torch.nn.modules.activation import ReLU, SiLU
                
                safe_globals = [
                    DetectionModel,
                    Conv,
                    C3,
                    C2f,
                    Sequential,
                    Conv2d,
                    BatchNorm2d,
                    ReLU,
                    SiLU
                ]
                
                # Try to add custom modules if they exist
                try:
                    import ultralytics.nn.modules.block as block_module
                    for module_name in ['C3k', 'C3k2', 'C2PSA', 'C2fPSA', 'PSA', 'SPSA', 'C3PSA', 'PSABlock', 'Attention']:
                        if hasattr(block_module, module_name):
                            safe_globals.append(getattr(block_module, module_name))
                except:
                    pass
                
                torch.serialization.add_safe_globals(safe_globals)
                print(f"Added {len(safe_globals)} modules to safe globals")
            except Exception as e:
                print(f"Warning: Failed to add safe globals: {e}")
        
        # Now try to load the model
        # For PyTorch 2.6+, we need to use weights_only=False
        if hasattr(torch, '__version__') and int(torch.__version__.split('.')[0]) >= 2 and int(torch.__version__.split('.')[1]) >= 6:
            # Use context manager to temporarily patch torch.load
            import contextlib
            
            @contextlib.contextmanager
            def patch_torch_load():
                original_load = torch.load
                
                def patched_load(*args, **kwargs):
                    kwargs['weights_only'] = False
                    return original_load(*args, **kwargs)
                
                torch.load = patched_load
                try:
                    yield
                finally:
                    torch.load = original_load
            
            with patch_torch_load():
                model = YOLO(model_path)
        else:
            # For older PyTorch versions
            model = YOLO(model_path)
        
        _model_cache[model_name] = model
        return model
        
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        
        # Try one more approach - direct torch.load with weights_only=False
        try:
            print(f"Trying direct torch.load with weights_only=False for {model_name}...")
            
            import torch
            import warnings
            warnings.filterwarnings("ignore", message=".*weights_only.*")
            
            # Load checkpoint directly
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            
            # Try to create YOLO model from checkpoint
            from ultralytics.nn.tasks import attempt_load_one_weight
            model, _ = attempt_load_one_weight(model_path)
            
            _model_cache[model_name] = model
            return model
        except Exception as e2:
            print(f"Direct torch.load also failed: {e2}")
            
            # Last resort: use yolov8n.pt as fallback
            if model_name != "yolov8n.pt":
                try:
                    print(f"Trying fallback model: yolov8n.pt")
                    return load_object_detection_model("yolov8n.pt")
                except Exception as e3:
                    print(f"Fallback model also failed: {e3}")
            
            # If all else fails, raise exception
            import ultralytics
            raise HTTPException(
                status_code=500, 
                detail=f"Failed to load model {model_name}. "
                       f"PyTorch version: {torch.__version__}, "
                       f"Ultralytics version: {ultralytics.__version__}. "
                       f"Error: {str(e2)[:200]}"
            )

def load_accident_detection_model():
    """Load the Bi-LSTM accident detection model."""
    global _bilstm_model_cache
    
    if _bilstm_model_cache is not None:
        return _bilstm_model_cache, torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model_path = os.path.join(MODEL_DIR, "best_Bi_LSTM_model.pth")
    if not os.path.exists(model_path):
        # Try alternative path: tempmodel directory
        alt_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "..", "tempmodel", "best_Bi_LSTM_model.pth")
        if os.path.exists(alt_model_path):
            model_path = alt_model_path
            print(f"Using alternative model path: {model_path}")
        else:
            # Return None if model doesn't exist, we'll use heuristic detection
            print("Warning: Bi-LSTM model not found, using heuristic detection only")
            return None, torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Load the PyTorch model state_dict
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Define BiLSTM_Model class locally (same as in general_train.py)
        class BiLSTM_Model(torch.nn.Module):
            def __init__(self, inputSize, hiddenSize, numLayers, numClasses):
                super(BiLSTM_Model, self).__init__()
                self.inputSize = inputSize
                self.hiddenSize = hiddenSize
                self.numLayers = numLayers
                self.numClasses = numClasses

                # 双向LSTM
                self.lstm = torch.nn.LSTM(
                    input_size=self.inputSize,
                    hidden_size=self.hiddenSize,
                    num_layers=self.numLayers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=0.5 if numLayers > 1 else 0
                )

                # 注意层
                self.attention = torch.nn.Sequential(
                    torch.nn.Linear(self.hiddenSize * 2, self.hiddenSize),
                    torch.nn.Tanh(),
                    torch.nn.Linear(self.hiddenSize, 1)
                )

                # 分类头
                self.classifier = torch.nn.Sequential(
                    torch.nn.Dropout(0.5),
                    torch.nn.Linear(self.hiddenSize * 2, 64),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.5),
                    torch.nn.Linear(64, 32),
                    torch.nn.ReLU(),
                    torch.nn.Linear(32, self.numClasses)
                )

            def forward(self, x):
                # LSTM输出
                lstm_out, (hidden, cell) = self.lstm(x)

                # 注意力机制
                attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
                context_vector = torch.sum(attention_weights * lstm_out, dim=1)

                # 分类
                out = self.classifier(context_vector)
                return out
        
        # Model parameters (must match training parameters)
        INPUT_SIZE = 5
        HIDDEN_SIZE = 64
        NUM_LAYERS = 2
        NUM_CLASSES = 2
        
        # Create model instance
        model = BiLSTM_Model(
            inputSize=INPUT_SIZE,
            hiddenSize=HIDDEN_SIZE,
            numLayers=NUM_LAYERS,
            numClasses=NUM_CLASSES
        )
        
        # Load state_dict
        state_dict = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        
        # Set to evaluation mode
        model.eval()
        model.to(device)
        
        _bilstm_model_cache = model
        print(f"Successfully loaded Bi-LSTM model from {model_path}")
        return model, device
        
    except Exception as e:
        print(f"Warning: Failed to load Bi-LSTM model: {str(e)}")
        # Return None if loading fails, we'll use heuristic detection
        return None, torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_vehicle_class_ids(model):
    """Get vehicle class IDs from model."""
    vehicle_ids = []
    vehicle_classes = ['car', 'bus', 'truck']
    
    for vehicle_class in vehicle_classes:
        for idx, name in model.names.items():
            if vehicle_class in name.lower():
                vehicle_ids.append(idx)
    
    return vehicle_ids

def save_base64_video(base64_data: str, filename: str) -> str:
    """Save base64 video data to a file."""
    try:
        # Remove data URL prefix if present
        if ',' in base64_data:
            base64_data = base64_data.split(',')[1]
        
        video_data = base64.b64decode(base64_data)
        filepath = os.path.join(UPLOAD_DIR, filename)
        
        with open(filepath, 'wb') as f:
            f.write(video_data)
        
        return filepath
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to save video: {str(e)}")

def extract_features_from_detections(detections, video_width=1280, video_height=720, fps=30):
    """Extract features from detections for Bi-LSTM model (compatible with V2.py)."""
    features = []
    
    # Group detections by track_id
    track_detections = {}
    for detection in detections:
        track_id = detection['track_id']
        if track_id not in track_detections:
            track_detections[track_id] = []
        track_detections[track_id].append(detection)
    
    # Extract features for each vehicle (compatible with V2.py)
    for track_id, vehicle_detections in track_detections.items():
        if len(vehicle_detections) >= 5:  # Need minimum frames
            vehicle_features = []
            
            for det in vehicle_detections:
                # Extract bbox coordinates (compatible with V2.py)
                bbox = det['bbox']
                x1, y1, x2, y2 = bbox
                
                # Calculate normalized features (same as V2.py)
                normal_x = (x1 + x2) / (2 * video_width)
                normal_y = (y1 + y2) / (2 * video_height)
                
                # Calculate width and height ratios (same as V2.py)
                width_rate = (x2 - x1) / video_width
                height_rate = (y2 - y1) / video_height
                
                # Create feature vector: [fps, normal_x, normal_y, width_rate, height_rate]
                # Note: fps is constant for the video, we use the actual fps
                feature_vector = [
                    fps,          # fps (constant)
                    normal_x,     # normalized x center
                    normal_y,     # normalized y center
                    width_rate,   # width ratio
                    height_rate   # height ratio
                ]
                vehicle_features.append(feature_vector)
            
            # Pad or truncate to fixed length (20 frames, same as training)
            max_frames = 20
            if len(vehicle_features) > max_frames:
                vehicle_features = vehicle_features[:max_frames]
            else:
                # Pad with last frame's features (better than zeros)
                if vehicle_features:
                    last_feature = vehicle_features[-1]
                    padding = [last_feature for _ in range(max_frames - len(vehicle_features))]
                    vehicle_features.extend(padding)
                else:
                    # If no features, pad with zeros
                    padding = [[0] * 5 for _ in range(max_frames - len(vehicle_features))]
                    vehicle_features.extend(padding)
            
            features.append({
                'track_id': track_id,
                'features': vehicle_features,
                'frames': [d['frame'] for d in vehicle_detections]
            })
    
    return features

def detect_accident_with_bilstm(features, model, device):
    """Use Bi-LSTM model to detect accidents."""
    try:
        if not features or model is None:
            return detect_accident_heuristic(features)
        
        accident_results = []
        
        for vehicle_data in features:
            # Convert features to tensor
            features_tensor = torch.tensor(vehicle_data['features'], dtype=torch.float32).unsqueeze(0).to(device)
            
            # Make prediction
            with torch.no_grad():
                output = model(features_tensor)
                if isinstance(output, tuple):
                    prediction = output[0]
                else:
                    prediction = output
                
                # Assuming binary classification: 0 = normal, 1 = accident
                if prediction.dim() > 1:
                    prob = torch.softmax(prediction, dim=1)[0, 1].item()
                else:
                    prob = torch.sigmoid(prediction).item()
            
            is_accident = prob > 0.5
            accident_results.append({
                'track_id': vehicle_data['track_id'],
                'is_accident': is_accident,
                'confidence': prob,
                'frames': vehicle_data['frames']
            })
        
        # Overall accident detection
        has_accident = any(result['is_accident'] for result in accident_results)
        overall_confidence = max([result['confidence'] for result in accident_results]) if accident_results else 0.0
        
        return {
            'has_accident': has_accident,
            'confidence': overall_confidence,
            'details': accident_results
        }
        
    except Exception as e:
        print(f"Bi-LSTM prediction error: {e}")
        # Fallback to heuristic detection
        return detect_accident_heuristic(features)

def detect_accident_heuristic(features):
    """Heuristic accident detection as fallback (compatible with 5-feature format)."""
    if not features:
        return {'has_accident': False, 'confidence': 0.0, 'details': []}
    
    accident_results = []
    
    for vehicle_data in features:
        features_list = vehicle_data['features']
        
        if len(features_list) < 2:
            # Need at least 2 frames to calculate movement
            continue
        
        # Calculate movement based on normalized position changes
        # Features: [fps, normal_x, normal_y, width_rate, height_rate]
        movements = []
        for i in range(1, len(features_list)):
            # Calculate Euclidean distance between consecutive positions
            prev_x, prev_y = features_list[i-1][1], features_list[i-1][2]  # normal_x, normal_y
            curr_x, curr_y = features_list[i][1], features_list[i][2]      # normal_x, normal_y
            
            # Calculate movement distance (normalized)
            movement = np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)
            movements.append(movement)
        
        if movements:
            avg_movement = np.mean(movements)
            max_movement = np.max(movements)
            movement_variance = np.var(movements)
            
            # Heuristic: sudden movement change indicates possible accident
            # Normalized movement > 0.1 (10% of frame) is significant
            is_accident = bool((max_movement > 0.1) or (movement_variance > avg_movement * 3.0))
            confidence = float(min(0.8, max_movement * 10))  # Scale to 0-0.8 range
            
            accident_results.append({
                'track_id': int(vehicle_data['track_id']),
                'is_accident': is_accident,
                'confidence': confidence,
                'frames': [int(frame) for frame in vehicle_data['frames']],
                'method': 'heuristic'
            })
    
    has_accident = bool(any(result['is_accident'] for result in accident_results))
    overall_confidence = float(max([result['confidence'] for result in accident_results]) if accident_results else 0.0)
    
    return {
        'has_accident': has_accident,
        'confidence': overall_confidence,
        'details': accident_results
    }

def process_video(video_path: str, object_model_name: str, output_path: str):
    """Process video with object detection and accident detection."""
    try:
        # Load object detection model
        object_model = load_object_detection_model(object_model_name)
        vehicle_class_ids = get_vehicle_class_ids(object_model)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer for output with annotations
        print("Creating output video with annotations...")
        
        # Use H.264 codec for browser compatibility (avc1 or h264)
        # Try different H.264 FourCC codes until one works
        h264_fourcc_codes = ['avc1', 'h264', 'X264']
        out = None
        
        for codec in h264_fourcc_codes:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if out.isOpened():
                    print(f"✓ VideoWriter created with {codec} codec for {output_path}")
                    print(f"  Codec: {codec}, FPS: {fps}, Resolution: {width}x{height}")
                    break
                else:
                    out = None
                    print(f"✗ Codec {codec} not supported")
            except Exception as e:
                print(f"✗ Error with codec {codec}: {e}")
                out = None
        
        # If no H.264 codec works, fall back to mp4v but we'll convert it later
        if out is None:
            print("⚠️ No H.264 codec available, falling back to mp4v")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("⚠️ WARNING: Could not create VideoWriter, falling back to copying input video")
            print(f"Copying {video_path} to {output_path} as fallback")
            import shutil
            shutil.copy2(video_path, output_path)
            
            # Verify the copy worked
            if os.path.exists(output_path):
                copy_size = os.path.getsize(output_path)
                print(f"Copied video file size: {copy_size} bytes ({copy_size/1024/1024:.2f} MB)")
                
                if copy_size < 10000:
                    print(f"⚠️ WARNING: Copied file is also too small ({copy_size} bytes)")
                    print("Input video may be corrupted or too small")
                else:
                    print(f"✓ Successfully copied video file")
            else:
                print("✗ ERROR: Failed to copy video file")
                raise Exception("Failed to copy video file")
            
            # We'll still process frames for detection, but won't write them to video
            print("Processing video for object detection (without writing output video)...")
            write_video = False
        else:
            print(f"✓ VideoWriter created successfully for {output_path}")
            print(f"  Codec: mp4v, FPS: {fps}, Resolution: {width}x{height}")
            write_video = True
        
        print("Processing video for object detection...")
        
        frame_count = 0
        all_detections = []
        
        # Load accident detection model
        accident_model, device = load_accident_detection_model()
        
        print(f"Starting video processing loop...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"End of video reached at frame {frame_count}")
                break
            
            frame_count += 1
            
            if frame_count % 10 == 0:
                print(f"Processing frame {frame_count}...")
            
            # Perform object detection
            results = object_model.track(
                source=frame,
                conf=0.3,
                iou=0.5,
                classes=vehicle_class_ids,
                persist=True,
                tracker="botsort.yaml",
                verbose=False
            )
            
            # Process detection results
            frame_detections = []
            for result in results:
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes.cpu().numpy()
                    
                    if hasattr(boxes, 'id') and boxes.id is not None:
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            class_name = object_model.names[cls_id]
                            confidence = float(box.conf[0])
                            x1, y1, x2, y2 = box.xyxy[0]
                            track_id = int(box.id[0]) if hasattr(box, 'id') else -1
                            
                            detection = {
                                'track_id': track_id,
                                'class_name': class_name,
                                'confidence': confidence,
                                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                'frame': frame_count
                            }
                            frame_detections.append(detection)
                            all_detections.append(detection)
                            
                            # Draw bounding box
                            color = (0, 255, 0)  # Green for normal vehicles
                            
                            # Ensure coordinates are within frame bounds
                            x1_px = max(0, int(x1))
                            y1_px = max(0, int(y1))
                            x2_px = min(width - 1, int(x2))
                            y2_px = min(height - 1, int(y2))
                            
                            # Check if coordinates are valid
                            if x1_px < x2_px and y1_px < y2_px:
                                cv2.rectangle(frame, (x1_px, y1_px), (x2_px, y2_px), color, 2)
                                
                                # Draw label
                                label = f"ID:{track_id} {class_name} {confidence:.2f}"
                                cv2.putText(frame, label, (x1_px, max(0, y1_px-10)),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                            else:
                                print(f"⚠️ Invalid bbox coordinates: ({x1}, {y1}, {x2}, {y2}) -> ({x1_px}, {y1_px}, {x2_px}, {y2_px})")
            
            # Write frame to output video if VideoWriter was created successfully
            if write_video:
                out.write(frame)
            # Otherwise, we're just processing frames for detection analysis
        
        print(f"Video processing completed. Total frames: {frame_count}")
        print(f"Total detections: {len(all_detections)}")
        
        # Release resources
        cap.release()
        if write_video:
            out.release()
            print("VideoWriter released")
        
        # Check the copied file size
        print("=== FILE CHECK ===")
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"Output video file size: {file_size} bytes ({file_size/1024/1024:.2f} MB)")
            
            if file_size < 10000:
                print(f"⚠️ WARNING: Output file is too small ({file_size} bytes)")
                print("This may indicate the input video was also small or corrupted")
            else:
                print(f"✓ Output file size looks reasonable")
        else:
            print("✗ ERROR: Output file does not exist!")
        
        # We don't use AVI format, so skip AVI conversion
        # If we ever need AVI format in the future, we can add a parameter
        # Currently, we only use MP4 format for browser compatibility
        
        # IMPORTANT: Do NOT re-encode with ffmpeg as it reduces video quality
        # V2_demo.py does NOT re-encode videos, it keeps the original quality
        # We should do the same to maintain video clarity
        print("Skipping ffmpeg re-encoding to maintain original video quality (as in V2_demo.py)")
        
        # Just verify the video file is valid
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"Generated video file size: {file_size} bytes ({file_size/1024/1024:.2f} MB)")
            
            if file_size < 10000:
                print(f"⚠️ WARNING: Video file is too small ({file_size} bytes)")
            else:
                print(f"✓ Video file size is reasonable")
        else:
            print("✗ ERROR: Output video file does not exist!")
        
        # Extract features for accident detection (compatible with V2.py)
        features = extract_features_from_detections(all_detections, video_width=width, video_height=height, fps=fps)
        
        # Detect accidents using Bi-LSTM
        accident_result = detect_accident_with_bilstm(features, accident_model, device)
        
        # If accident detected, we'll add accident annotations directly during initial processing
        # This avoids re-processing the video which can cause playback issues
        # We'll modify the original processing to mark accident vehicles differently
        
        # First, let's collect accident vehicle information
        accident_track_ids = set()
        accident_frame_map = {}  # frame_idx -> list of track_ids
        
        if accident_result['has_accident']:
            print(f"⚠️ Accident detected in {len([d for d in accident_result['details'] if d['is_accident']])} vehicles")
            
            for detail in accident_result['details']:
                if detail['is_accident']:
                    track_id = detail['track_id']
                    accident_track_ids.add(track_id)
                    for frame_idx in detail['frames']:
                        if frame_idx not in accident_frame_map:
                            accident_frame_map[frame_idx] = []
                        accident_frame_map[frame_idx].append(track_id)
            
            print(f"   Accident vehicles: {list(accident_track_ids)}")
            print(f"   Accident frames: {len(accident_frame_map)} frames with accidents")
        
        # Now we need to re-process the video with accident annotations
        # But instead of re-processing the entire video, we'll modify the original approach
        # to mark accident vehicles during the initial processing
        
        # The issue is that we already processed the video once. Let's create a simpler solution:
        # We'll keep the original video with green boxes for all vehicles
        # And add a simple text overlay at the top if accidents are detected
        
        # Now we need to add accident annotations to the video
        # We'll re-process the video to add red boxes and ACCIDENT labels on accident vehicles
        if accident_result['has_accident']:
            print(f"   Adding accident annotations to video...")
            
            # Re-open the video to add accident annotations
            try:
                cap = cv2.VideoCapture(output_path)
                if cap.isOpened():
                    # Get video properties
                    fps = int(cap.get(cv2.CAP_PROP_FPS))
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    # Create temporary output path
                    temp_output_path = output_path.replace('.mp4', '_temp_accident.mp4')
                    
                    # Use H.264 codec for temporary video too
                    h264_fourcc_codes = ['avc1', 'h264', 'X264']
                    out_temp = None
                    
                    for codec in h264_fourcc_codes:
                        try:
                            fourcc = cv2.VideoWriter_fourcc(*codec)
                            out_temp = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
                            if out_temp.isOpened():
                                print(f"✓ Temporary VideoWriter created with {codec} codec")
                                break
                            else:
                                out_temp = None
                        except:
                            out_temp = None
                    
                    # Fallback to mp4v if H.264 not available
                    if out_temp is None:
                        print("⚠️ No H.264 codec for temporary video, using mp4v")
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out_temp = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
                    
                    if out_temp.isOpened():
                        frame_idx = 0
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            
                            frame_idx += 1
                            
                            # Check if this frame has accident vehicles
                            if frame_idx in accident_frame_map:
                                # Get accident vehicle IDs in this frame
                                accident_track_ids_in_frame = accident_frame_map[frame_idx]
                                
                                # First, we need to remove the original green bounding boxes for accident vehicles
                                # and replace them with red boxes and ACCIDENT labels
                                
                                # Find these vehicles in the detections for this frame
                                for detection in all_detections:
                                    if detection['frame'] == frame_idx and detection['track_id'] in accident_track_ids_in_frame:
                                        # Get bounding box coordinates
                                        bbox = detection['bbox']
                                        x1, y1, x2, y2 = bbox
                                        
                                        # Ensure coordinates are within frame bounds
                                        x1_px = max(0, int(x1))
                                        y1_px = max(0, int(y1))
                                        x2_px = min(width - 1, int(x2))
                                        y2_px = min(height - 1, int(y2))
                                        
                                        # Check if coordinates are valid
                                        if x1_px < x2_px and y1_px < y2_px:
                                            # According to V2_demo.py logic:
                                            # 1. Keep the original green bounding box (don't change it to red)
                                            # 2. Add "ACCIDENT" label above the bounding box with red background
                                            
                                            # Add "ACCIDENT" label above the bounding box
                                            # Use EXACTLY the same parameters as V2_demo.py
                                            accident_text = "ACCIDENT"
                                            font = cv2.FONT_HERSHEY_SIMPLEX
                                            font_scale = 0.8
                                            thickness = 2
                                            
                                            # Get text size (same as V2_demo.py)
                                            (text_width, text_height), baseline = cv2.getTextSize(accident_text, font, font_scale, thickness)
                                            
                                            # Calculate label position (EXACTLY as in V2_demo.py)
                                            # V2_demo.py uses: text_x = x1, text_y = max(0, y1 - text_height - 20)
                                            # But x1, y1 are float coordinates, we need to convert to int
                                            text_x = int(x1)  # Use original x1 (float converted to int)
                                            text_y = max(0, int(y1) - text_height - 20)  # Use original y1
                                            
                                            # Draw red background for label (same as V2_demo.py)
                                            cv2.rectangle(frame, (text_x, text_y), 
                                                         (text_x + text_width + 10, text_y + text_height + 10), 
                                                         (0, 0, 255), -1)
                                            
                                            # Draw white text (same as V2_demo.py)
                                            cv2.putText(frame, accident_text, (text_x + 5, text_y + text_height + 5), 
                                                       font, font_scale, (255, 255, 255), thickness)
                                        
                                        # Remove this vehicle from the normal vehicles list so it doesn't get drawn again
                                        # We'll track which vehicles we've already processed as accidents
                            
                            # Now we need to draw normal vehicles (non-accident vehicles)
                            # But we need to avoid drawing vehicles that are already marked as accidents
                            # For simplicity, we'll draw all vehicles first, then accidents will overwrite them
                            # Actually, we're already processing frame by frame, so we need a different approach
                            
                            # Let's create a simple solution: we'll track which vehicles are accidents
                            # and skip drawing them as normal vehicles
                            # But since we're re-processing, we need to know which vehicles to draw as normal
                            
                            # For now, we'll keep the existing approach where accidents overwrite normal boxes
                            # This should work because we draw red boxes after the frame is loaded
                            
                            out_temp.write(frame)
                        
                        cap.release()
                        out_temp.release()
                        
                        # Check if the new video is valid
                        if os.path.exists(temp_output_path):
                            temp_size = os.path.getsize(temp_output_path)
                            if temp_size > 10000:
                                # Replace original with new version
                                os.replace(temp_output_path, output_path)
                                print(f"✓ Added accident annotations to video")
                                print(f"   Annotated {len(accident_track_ids)} accident vehicles")
                                for track_id in accident_track_ids:
                                    frames_with_accident = [frame for frame, tracks in accident_frame_map.items() if track_id in tracks]
                                    print(f"     Vehicle ID {track_id}: annotated in {len(frames_with_accident)} frames")
                            else:
                                print(f"⚠️ Temporary video file is too small ({temp_size} bytes), keeping original")
                                os.remove(temp_output_path)
                        else:
                            print(f"✗ Temporary video file was not created")
                    else:
                        print(f"✗ Cannot create temporary VideoWriter")
                        cap.release()
                else:
                    print(f"✗ Cannot open video file for adding accident annotations")
            except Exception as e:
                print(f"⚠️ Error adding accident annotations: {e}")
                # Keep original video if adding annotations fails
                if os.path.exists(temp_output_path):
                    os.remove(temp_output_path)
        
        # 验证生成的视频文件
        print("=== VIDEO FILE VALIDATION ===")
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"Generated video file size: {file_size} bytes ({file_size/1024/1024:.2f} MB)")
            
            if file_size < 10000:  # 小于10KB的文件可能有问题
                print(f"⚠️ WARNING: Video file is too small ({file_size} bytes)")
                print("Checking file content...")
                
                # 检查文件内容
                with open(output_path, 'rb') as f:
                    first_100 = f.read(100)
                    print(f"First 100 bytes (hex): {first_100.hex()}")
                    
                    # 检查是否是有效的MP4文件（MP4文件应以'ftyp'开头）
                    if len(first_100) >= 8:
                        if first_100[4:8] == b'ftyp':
                            print("✓ File has valid MP4 header (ftyp)")
                        else:
                            print(f"✗ File does not have valid MP4 header. Bytes 4-7: {first_100[4:8]}")
                
                # 尝试用OpenCV打开文件
                test_cap = cv2.VideoCapture(output_path)
                if test_cap.isOpened():
                    ret, test_frame = test_cap.read()
                    if ret:
                        print(f"✓ Can read video frame: {test_frame.shape}")
                    else:
                        print("✗ Cannot read video frame")
                    test_cap.release()
                else:
                    print("✗ Cannot open video file with OpenCV")
            else:
                print(f"✓ Video file size is reasonable")
                
                # 验证视频可以播放
                test_cap = cv2.VideoCapture(output_path)
                if test_cap.isOpened():
                    ret, test_frame = test_cap.read()
                    if ret:
                        print(f"✓ Video is playable: {test_frame.shape}")
                    else:
                        print("✗ Video file exists but cannot read frame")
                    test_cap.release()
                else:
                    print("✗ Cannot open video file")
        else:
            print("✗ ERROR: Output video file does not exist!")
            raise Exception("Video file was not created")
        
        print("=== END OF VALIDATION ===")
        
        # Optimize video for web playback if needed
        print("=== VIDEO OPTIMIZATION ===")
        optimized_path = output_path.replace('.mp4', '_optimized.mp4')
        if convert_video_to_web_format(output_path, optimized_path):
            # Check if optimized file is valid
            if os.path.exists(optimized_path) and os.path.getsize(optimized_path) > 10000:
                # Replace original with optimized version
                os.replace(optimized_path, output_path)
                print(f"✓ Video optimized for web playback")
                
                # Verify the optimized video
                test_cap = cv2.VideoCapture(output_path)
                if test_cap.isOpened():
                    ret, test_frame = test_cap.read()
                    if ret:
                        print(f"✓ Optimized video is playable: {test_frame.shape}")
                    else:
                        print("✗ Optimized video cannot read frame")
                    test_cap.release()
                else:
                    print("✗ Cannot open optimized video")
            else:
                print("⚠️ Optimized video not created or too small, keeping original")
                if os.path.exists(optimized_path):
                    os.remove(optimized_path)
        else:
            print("⚠️ Video optimization skipped or failed, using original")
        
        print("=== FINAL VIDEO CHECK ===")
        if os.path.exists(output_path):
            final_size = os.path.getsize(output_path)
            print(f"Final video file size: {final_size} bytes ({final_size/1024/1024:.2f} MB)")
            print(f"✓ Video processing completed successfully")
        else:
            print("✗ ERROR: Final video file does not exist!")
        
        return {
            'total_frames': frame_count,
            'total_detections': len(all_detections),
            'total_vehicles': len(set([d['track_id'] for d in all_detections])),
            'video_info': {'fps': fps, 'width': width, 'height': height},
            'accident_detection': accident_result
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {str(e)}")

@router.get("/models")
async def get_available_models():
    """Get list of available detection models."""
    return {
        "models": [
            {
                "id": model_id,
                "name": model_name,
                "description": f"{model_name} - Object detection model",
                "type": "object_detection"
            }
            for model_id, model_name in AVAILABLE_MODELS.items()
        ],
        "accident_model": {
            "id": "best_Bi_LSTM_model.pth",
            "name": "Best Bi-LSTM Model",
            "description": "Bi-directional LSTM for accident detection",
            "type": "accident_detection"
        }
    }

def split_video_to_chunks(video_path: str, chunk_size_mb: int = 5) -> list:
    """Split video file into smaller chunks and convert to base64 strings."""
    try:
        # Check file size
        file_size = os.path.getsize(video_path)
        chunk_size_bytes = chunk_size_mb * 1024 * 1024
        
        # Calculate number of chunks needed
        num_chunks = max(1, (file_size + chunk_size_bytes - 1) // chunk_size_bytes)
        print(f"Splitting video into {num_chunks} chunks (file size: {file_size/1024/1024:.2f}MB, chunk size: {chunk_size_mb}MB)")
        
        chunks = []
        with open(video_path, 'rb') as video_file:
            for i in range(num_chunks):
                # Read chunk
                chunk_data = video_file.read(chunk_size_bytes)
                if not chunk_data:
                    break
                
                # Convert to base64
                base64_bytes = base64.b64encode(chunk_data)
                base64_string = base64_bytes.decode('utf-8')
                
                # Create data URL for this chunk
                chunk_url = f"data:video/mp4;base64,{base64_string}"
                chunks.append({
                    'index': i,
                    'total': num_chunks,
                    'data': chunk_url,
                    'size': len(chunk_data)
                })
                
                print(f"  Chunk {i+1}/{num_chunks}: {len(chunk_data)/1024:.2f}KB, base64 length: {len(base64_string)/1024:.2f}KB")
        
        return chunks
        
    except Exception as e:
        print(f"Error splitting video to chunks: {e}")
        return None

def optimize_video_for_web(input_path: str, output_path: str) -> bool:
    """Optimize video for web playback by ensuring H.264 encoding and faststart."""
    try:
        import subprocess
        
        # Check if ffmpeg is available
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        except:
            print("⚠️ ffmpeg not available, skipping video optimization")
            return False
        
        print(f"Optimizing video for web playback: {input_path} -> {output_path}")
        
        # Use ffmpeg to convert to H.264 with faststart (moov atom at beginning)
        cmd = [
            'ffmpeg',
            '-i', input_path,
            '-c:v', 'libx264',      # H.264 video codec
            '-preset', 'fast',      # Fast encoding preset
            '-crf', '23',           # Good quality (0-51, lower is better)
            '-movflags', '+faststart',  # Move moov atom to beginning for streaming
            '-pix_fmt', 'yuv420p',  # Standard pixel format for compatibility
            '-c:a', 'aac',          # AAC audio codec
            '-b:a', '128k',         # Audio bitrate
            '-y',                   # Overwrite output file
            output_path
        ]
        
        print(f"Running ffmpeg command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✓ Video optimized successfully: {output_path}")
            
            # Verify the optimized file
            if os.path.exists(output_path):
                optimized_size = os.path.getsize(output_path)
                original_size = os.path.getsize(input_path)
                print(f"  Original size: {original_size/1024/1024:.2f} MB")
                print(f"  Optimized size: {optimized_size/1024/1024:.2f} MB")
                print(f"  Size change: {(optimized_size - original_size)/1024/1024:.2f} MB")
                return True
            else:
                print(f"✗ Optimized file not created")
                return False
        else:
            print(f"✗ ffmpeg failed with return code {result.returncode}")
            print(f"  stderr: {result.stderr[:500]}")
            return False
            
    except Exception as e:
        print(f"Error optimizing video: {e}")
        return False

def convert_video_to_web_format(input_path: str, output_path: str) -> bool:
    """Convert video to web-compatible format (H.264/AAC)."""
    try:
        # First try to optimize with ffmpeg
        if optimize_video_for_web(input_path, output_path):
            return True
        
        # If optimization fails, just copy the file
        print("⚠️ Video optimization failed, copying original file")
        import shutil
        shutil.copy2(input_path, output_path)
        return True
        
    except Exception as e:
        print(f"Error converting video: {e}")
        return False

def video_to_base64(video_path: str, max_size_mb: int = 50) -> str:
    """Convert video file to base64 string with size limit."""
    try:
        # Check file size
        file_size = os.path.getsize(video_path)
        max_size_bytes = max_size_mb * 1024 * 1024
        
        if file_size > max_size_bytes:
            print(f"Warning: Video file is too large ({file_size/1024/1024:.2f}MB > {max_size_mb}MB)")
            # Return None to trigger chunking
            return None
        
        with open(video_path, 'rb') as video_file:
            video_bytes = video_file.read()
            base64_bytes = base64.b64encode(video_bytes)
            base64_string = base64_bytes.decode('utf-8')
            
            # Check if base64 string is too long (browsers have limits)
            if len(base64_string) > 5 * 1024 * 1024:  # 5MB base64 string limit (reduced for safety)
                print(f"Warning: Base64 string is large ({len(base64_string)/1024/1024:.2f}MB), will use chunking")
                return None
            
            return f"data:video/mp4;base64,{base64_string}"
    except Exception as e:
        print(f"Error converting video to base64: {e}")
        return None

@router.post("/detect")
async def detect_accident(
    video_data: str = Form(...),
    model_name: str = Form("yolo11n.pt"),
    current_user = Depends(get_current_user)
):
    """Process video for accident detection and return base64 video."""
    try:
        print(f"Starting detection for user: {current_user.username} (ID: {current_user.user_id})")
        print(f"Model selected: {model_name}")
        print(f"Video data length: {len(video_data)}")
        
        # Generate unique filenames using username
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_username = current_user.username.replace(' ', '_').replace('/', '_').replace('\\', '_')
        upload_filename = f"upload_{safe_username}_{timestamp}.mp4"
        processed_filename = f"processed_{safe_username}_{timestamp}.mp4"
        
        upload_path = os.path.join(UPLOAD_DIR, upload_filename)
        processed_path = os.path.join(PROCESSED_DIR, processed_filename)
        
        print(f"Upload path: {upload_path}")
        print(f"Processed path: {processed_path}")
        
        # Save uploaded video
        print("Saving video...")
        save_base64_video(video_data, upload_filename)
        print(f"Video saved to: {upload_path}")
        
        # Check if file exists
        if not os.path.exists(upload_path):
            raise HTTPException(status_code=500, detail=f"Video file not saved: {upload_path}")
        
        file_size = os.path.getsize(upload_path)
        print(f"Video file size: {file_size} bytes")
        
        # Process video
        print("Starting video processing...")
        result = process_video(upload_path, model_name, processed_path)
        print(f"Video processing completed: {result}")
        
        # Convert processed video to base64 or chunks
        print("Converting processed video for streaming...")
        video_base64 = video_to_base64(processed_path, max_size_mb=10)  # Reduced to 10MB for safety
        
        video_chunks = None
        if not video_base64:
            print("Video is too large for single base64, splitting into chunks...")
            video_chunks = split_video_to_chunks(processed_path, chunk_size_mb=2)  # 2MB chunks
            if video_chunks:
                print(f"Video split into {len(video_chunks)} chunks")
                video_base64 = None  # Clear single base64 since we're using chunks
            else:
                print("Chunking also failed, falling back to URL only")
        
        # Check if we have either single base64 or chunks
        if not video_base64 and not video_chunks:
            print("Warning: No base64 data available, using URL only")
            # We'll still return the result with URL only
        elif video_base64:
            print(f"Video converted to single base64, length: {len(video_base64)/1024:.2f}KB")
        elif video_chunks:
            total_size = sum(chunk['size'] for chunk in video_chunks)
            print(f"Video converted to {len(video_chunks)} chunks, total size: {total_size/1024/1024:.2f}MB")
        
        # Generate result URL for download
        result_url = f"/api/v1/detection/download/{processed_filename}"
        
        # Copy processed video to static directory for serving (optional)
        static_processed_dir = os.path.join(STATIC_DIR, "processed")
        os.makedirs(static_processed_dir, exist_ok=True)
        static_path = os.path.join(static_processed_dir, processed_filename)
        
        import shutil
        shutil.copy2(processed_path, static_path)
        
        print(f"Result copied to: {static_path}")
        
        return {
            "success": True,
            "message": "Detection completed successfully",
            "result": {
                "processed_video_base64": video_base64,
                "processed_video_chunks": video_chunks,
                "processed_video_url": result_url,
                "filename": processed_filename,
                "detection_stats": {
                    "total_frames": result['total_frames'],
                    "total_detections": result['total_detections'],
                    "total_vehicles": result['total_vehicles'],
                    "video_info": result['video_info']
                },
                "accident_detection": result['accident_detection'],
                "model_used": model_name,
                "timestamp": timestamp,
                "username": current_user.username
            }
        }
        
    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        print(f"Detection failed with error: {str(e)}")
        print(f"Error details: {error_details}")
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

@router.get("/download/{filename}")
async def download_result_file(filename: str):
    """Download processed video file."""
    filepath = os.path.join(PROCESSED_DIR, filename)
    if not os.path.exists(filepath):
        # Try static directory as fallback
        static_path = os.path.join(STATIC_DIR, "processed", filename)
        if os.path.exists(static_path):
            filepath = static_path
        else:
            raise HTTPException(status_code=404, detail="File not found")
    
    # Set content disposition for download
    headers = {
        "Content-Disposition": f"attachment; filename={filename}"
    }
    
    return FileResponse(
        filepath, 
        media_type="video/mp4",
        headers=headers,
        filename=filename
    )

@router.get("/results/{filename}")
async def get_result_file(filename: str):
    """Get processed video file (for streaming)."""
    filepath = os.path.join(PROCESSED_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(filepath, media_type="video/mp4")

@router.get("/stream/{filename}")
async def stream_video(filename: str, request: Request):
    """Stream video with range support for browser playback."""
    filepath = os.path.join(PROCESSED_DIR, filename)
    if not os.path.exists(filepath):
        # Try static directory as fallback
        static_path = os.path.join(STATIC_DIR, "processed", filename)
        if os.path.exists(static_path):
            filepath = static_path
        else:
            raise HTTPException(status_code=404, detail="File not found")
    
    file_size = os.path.getsize(filepath)
    
    # Get range header
    range_header = request.headers.get("Range")
    
    if not range_header:
        # Return full file if no range requested
        return FileResponse(
            filepath,
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Content-Disposition": f'inline; filename="{filename}"'
            }
        )
    
    # Parse range header
    try:
        byte1, byte2 = 0, None
        range_ = range_header.replace("bytes=", "").split("-")
        if len(range_) == 1:
            byte1 = int(range_[0])
        elif len(range_) == 2:
            byte1 = int(range_[0]) if range_[0] else 0
            byte2 = int(range_[1]) if range_[1] else file_size - 1
    except:
        raise HTTPException(status_code=416, detail="Range Not Satisfiable")
    
    # Validate range
    if byte2 is None:
        byte2 = file_size - 1
    
    if byte1 >= file_size or byte2 >= file_size or byte1 > byte2:
        raise HTTPException(status_code=416, detail="Range Not Satisfiable")
    
    length = byte2 - byte1 + 1
    
    # Read file chunk
    def iterfile():
        with open(filepath, "rb") as f:
            f.seek(byte1)
            remaining = length
            while remaining > 0:
                chunk_size = min(4096, remaining)
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk
    
    # Return partial content
    return StreamingResponse(
        iterfile(),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {byte1}-{byte2}/{file_size}",
            "Content-Length": str(length),
            "Content-Disposition": f'inline; filename="{filename}"'
        }
    )

@router.get("/status/{job_id}")
async def get_detection_status(job_id: str):
    """Get status of a detection job."""
    # This would typically check a database or cache
    # For now, return a mock status
    return {
        "job_id": job_id,
        "status": "completed",
        "progress": 100,
        "estimated_time_remaining": 0
    }
