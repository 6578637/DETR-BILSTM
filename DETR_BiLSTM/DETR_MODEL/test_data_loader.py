import torch
from config import Config
from dataset import get_dataloaders

print('测试数据加载器...')
print(f'设备: {Config.DEVICE}')

try:
    train_loader, val_loader = get_dataloaders()
    print(f'训练集大小: {len(train_loader.dataset)}')
    print(f'验证集大小: {len(val_loader.dataset)}')
    
    # 测试一个批次
    for images, targets in train_loader:
        print(f'图像形状: {images.shape}')
        print(f'目标数量: {len(targets)}')
        print(f'第一个目标的boxes形状: {targets[0]["boxes"].shape}')
        print(f'第一个目标的labels形状: {targets[0]["labels"].shape}')
        break
        
    print('数据加载器测试通过!')
except Exception as e:
    print(f'数据加载器测试失败: {e}')
    import traceback
    traceback.print_exc()
