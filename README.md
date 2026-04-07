# 基于DETR-BiLSTM的交通事故判定系统

## 项目简介

本项目是一个基于深度学习的交通事故判定系统，结合了DETR（Detection Transformer）目标检测模型和BiLSTM（双向长短期记忆网络）序列分析模型，用于从交通监控视频中检测和分析潜在的交通事故风险。

### 主要功能
- **目标检测**：使用DETR模型检测交通场景中的车辆、行人等目标
- **行为分析**：使用BiLSTM模型分析目标运动轨迹，识别异常行为模式
- **事故判定**：综合目标检测和行为分析结果，判定交通事故风险
- **Web界面**：提供用户友好的Web界面，支持视频上传和实时分析

## 项目结构

```
基于DETR-BiLSTM的交通事故判定系统/
├── DETR_BiLSTM/                    # 核心算法模块
│   ├── DETR_MODEL/                 # DETR目标检测模型
│   │   ├── config.py               # 模型配置
│   │   ├── dataset.py              # 数据集处理
│   │   ├── model.py                # DETR模型定义
│   │   ├── train.py                # 训练脚本
│   │   ├── inference.py            # 推理脚本
│   │   ├── loss.py                 # 损失函数
│   │   ├── data/                   # 数据集（应忽略）
│   │   ├── outputs/                # 训练输出（应忽略）
│   │   └── results/                # 推理结果（应忽略）
│   ├── BiLSTM_TRS_MODEL/           # BiLSTM轨迹分析模型
│   │   ├── train_BiLSTM.py         # BiLSTM训练
│   │   ├── train_LSTM.py           # LSTM训练
│   │   ├── inference_BiLSTM.py     # BiLSTM推理
│   │   └── inference_LSTM.py       # LSTM推理
│   ├── inference/                  # 视频推理模块
│   │   ├── integrated_video_detection.py      # 集成视频检测
│   │   ├── traffic_yolo_inference.py          # YOLO交通推理
│   │   └── video_detection_with_keyframes.py  # 关键帧检测
│   ├── extract/                    # 特征提取模块
│   ├── train/                      # 训练脚本
│   ├── Products/                   # 演示应用
│   ├── test_videos/                # 测试视频（应忽略）
│   ├── tempmodel/                  # 临时模型文件（应忽略）
│   └── README.md                   # 子模块说明
├── web-accident/                   # Web应用
│   ├── backend/                    # 后端服务
│   │   ├── app/                    # FastAPI应用
│   │   ├── uploads/                # 上传文件（应忽略）
│   │   ├── processed/              # 处理结果（应忽略）
│   │   └── static/                 # 静态文件
│   └── frontend/                   # 前端界面
│       ├── src/                    # 源代码
│       └── public/                 # 公共资源
├── tempmodel/                      # 模型文件（应忽略）
├── 识别模型训练数据图/              # 训练数据图表
├── check_current_gpu.py            # GPU检查脚本
├── convert_video.py                # 视频转换脚本
├── 数据库初始化.sql                 # 数据库初始化脚本
└── README.md                       # 本文件
```

## 环境配置

### 1. 创建Python环境
```bash
conda create -n car_detection python=3.11
conda activate car_detection
```

### 2. 安装PyTorch（CUDA 12.6）
```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### 3. 安装其他依赖
```bash
# 使用清华镜像加速
pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple ultralytics
pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple tqdm
pip3 install timm
pip3 install albumentations
pip install wandb scipy opencv-python pandas numpy matplotlib
```

### 4. Web应用依赖
```bash
# 后端依赖
cd web-accident/backend
pip install -r requirements.txt

# 前端依赖
cd ../frontend
npm install
```

## 快速开始

### 1. 目标检测训练
```bash
cd DETR_BiLSTM/DETR_MODEL
python train.py
```

### 2. BiLSTM轨迹分析训练
```bash
cd DETR_BiLSTM/BiLSTM_TRS_MODEL
python train_BiLSTM.py
```

### 3. 视频推理
```bash
cd DETR_BiLSTM/inference
python integrated_video_detection.py --video_path ../test_videos/v1.mp4
```

### 4. 启动Web应用
```bash
# 启动后端服务
cd web-accident/backend
uvicorn app.main:app --reload

# 启动前端服务（新终端）
cd web-accident/frontend
npm run dev
```

访问 http://localhost:5173 使用Web界面。

## 数据集

本项目使用DETRAC数据集进行车辆检测训练。由于数据集文件较大，未包含在仓库中。如需使用，请从以下地址下载：

- DETRAC数据集: http://detrac-db.rit.albany.edu/

下载后，将数据集放置在 `DETR_BiLSTM/DETR_MODEL/data/` 目录下。

## 模型文件

预训练模型文件较大，未包含在仓库中。如需使用，请从以下地址下载或自行训练：

- DETR模型: 训练生成或下载预训练权重
- YOLO模型: Ultralytics官方预训练权重
- BiLSTM模型: 训练生成

## 许可证

本项目仅供学术研究使用。

## 贡献

欢迎提交Issue和Pull Request来改进本项目。

## 联系方式

如有问题，请通过GitHub Issues反馈。
