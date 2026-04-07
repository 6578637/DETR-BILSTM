#!/usr/bin/env python3
"""
检查当前PyTorch GPU状态
"""

import torch
import sys
import subprocess
import os

def check_gpu_status():
    """检查GPU状态"""
    print("=" * 60)
    print("PyTorch GPU状态检查")
    print("=" * 60)
    
    # 基本系统信息
    print(f"\n1. 系统信息:")
    print(f"   Python版本: {sys.version}")
    print(f"   PyTorch版本: {torch.__version__}")
    
    # CUDA可用性
    print(f"\n2. CUDA可用性:")
    cuda_available = torch.cuda.is_available()
    print(f"   CUDA是否可用: {cuda_available}")
    
    if cuda_available:
        print(f"   CUDA版本: {torch.version.cuda}")
        print(f"   检测到的GPU数量: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            print(f"\n   GPU {i} 详细信息:")
            print(f"     名称: {torch.cuda.get_device_name(i)}")
            props = torch.cuda.get_device_properties(i)
            print(f"     内存总量: {props.total_memory / 1024**3:.2f} GB")
            print(f"     计算能力: {props.major}.{props.minor}")
            print(f"     多处理器数量: {props.multi_processor_count}")
            
        # GPU计算测试
        print(f"\n3. GPU计算测试:")
        try:
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            z = torch.matmul(x, y)
            print(f"   GPU计算测试成功!")
            print(f"   结果形状: {z.shape}")
            print(f"   设备: {z.device}")
            print(f"   数据类型: {z.dtype}")
        except Exception as e:
            print(f"   GPU计算测试失败: {e}")
    else:
        print(f"\n3. 问题诊断:")
        print(f"   PyTorch编译选项: {torch.__config__.show()}")
        
        # 检查可能的CUDA路径
        print(f"\n4. 环境检查:")
        env_vars = ["PATH", "CUDA_PATH", "CUDA_HOME"]
        for var in env_vars:
            value = os.environ.get(var, "未设置")
            if var == "PATH":
                # PATH太长，只显示是否包含CUDA
                if "CUDA" in value or "NVIDIA" in value:
                    print(f"   {var}: 包含CUDA/NVIDIA路径")
                else:
                    print(f"   {var}: 不包含CUDA/NVIDIA路径")
            else:
                print(f"   {var}: {value}")
    
    return cuda_available

def check_v2_gpu_readiness():
    """检查V2_demo.py GPU就绪状态"""
    print("\n" + "=" * 60)
    print("V2_demo.py GPU就绪检查")
    print("=" * 60)
    
    # 检查V2.py中的设备设置
    v2_path = "DETR_BiLSTM/BiLSTM_TRS_MODEL/V2.py"
    if os.path.exists(v2_path):
        print(f"\n1. 检查 {v2_path} 中的设备设置:")
        try:
            with open(v2_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if "torch.device('cuda'" in content:
                    print("   ✓ 代码中包含CUDA设备检测")
                else:
                    print("   ✗ 代码中未找到CUDA设备检测")
                    
                if "self.device = torch.device('cuda'" in content:
                    print("   ✓ 正确设置了设备变量")
                else:
                    print("   ✗ 设备变量设置可能有问题")
        except Exception as e:
            print(f"   读取文件失败: {e}")
    else:
        print(f"\n1. 警告: {v2_path} 不存在")
    
    # 检查YOLO模型路径
    print(f"\n2. 检查模型文件:")
    model_files = [
        "../tempmodel/DETRX.pt",
        "../tempmodel/best_Bi_LSTM_model.pth"
    ]
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"   ✓ {model_file} 存在")
            size = os.path.getsize(model_file) / (1024**2)  # MB
            print(f"     大小: {size:.2f} MB")
        else:
            print(f"   ✗ {model_file} 不存在")
    
    # 检查测试视频
    print(f"\n3. 检查测试视频:")
    video_dir = "../test_videos"
    if os.path.exists(video_dir):
        videos = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.mov', '.avi'))]
        if videos:
            print(f"   ✓ 找到 {len(videos)} 个测试视频")
            for v in videos[:3]:  # 显示前3个
                print(f"     - {v}")
            if len(videos) > 3:
                print(f"     ... 还有 {len(videos)-3} 个")
        else:
            print(f"   ✗ 未找到测试视频文件")
    else:
        print(f"   ✗ 测试视频目录不存在: {video_dir}")
    
    print(f"\n4. 运行建议:")
    if torch.cuda.is_available():
        print(f"   ✓ GPU可用，可以运行V2_demo.py进行GPU测试")
        print(f"   运行步骤:")
        print(f"   1. cd DETR_BiLSTM\\Products")
        print(f"   2. python V2_demo.py")
        print(f"   3. 观察输出中是否显示'Using device: cuda'")
    else:
        print(f"   ✗ GPU不可用，需要先设置GPU环境")
        print(f"   建议步骤:")
        print(f"   1. 运行 setup_gpu_environment.ps1 脚本")
        print(f"   2. 重启终端")
        print(f"   3. 再次运行此检查脚本")

def main():
    """主函数"""
    try:
        gpu_available = check_gpu_status()
        check_v2_gpu_readiness()
        
        print("\n" + "=" * 60)
        print("总结")
        print("=" * 60)
        
        if gpu_available:
            print("✅ 系统已准备好使用GPU运行V2_demo.py")
            print("\n下一步:")
            print("1. 打开新的终端窗口")
            print("2. 切换到目录: DETR_BiLSTM\\Products")
            print("3. 运行: python V2_demo.py")
            print("4. 观察输出，应该显示GPU相关信息")
        else:
            print("❌ 系统未准备好使用GPU")
            print("\n需要执行的步骤:")
            print("1. 以管理员身份运行PowerShell")
            print("2. 执行: .\\setup_gpu_environment.ps1")
            print("3. 按照脚本提示操作")
            print("4. 重启终端后再次检查")
            
    except Exception as e:
        print(f"\n❌ 检查过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
