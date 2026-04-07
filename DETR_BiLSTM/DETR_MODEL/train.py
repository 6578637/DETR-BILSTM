# train.py - 修改版（支持评估指标和结果保存）
import os
import time
import json
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')
from scipy.optimize import linear_sum_assignment

# 根据设备选择是否使用混合精度
if torch.cuda.is_available():
    from torch.cuda.amp import GradScaler, autocast
    USE_AMP = True
else:
    # CPU模式下不使用混合精度
    class DummyAutocast:
        def __init__(self, enabled=True):
            self.enabled = enabled
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    
    class DummyScaler:
        def __init__(self):
            pass
        def scale(self, loss):
            return loss
        def step(self, optimizer):
            optimizer.step()
        def update(self):
            pass
        def unscale_(self, optimizer):
            pass
    
    autocast = DummyAutocast
    GradScaler = DummyScaler
    USE_AMP = False

from config import Config
from dataset import get_dataloaders
from model import DETR, PostProcess
from loss import build_criterion


def save_checkpoint(model, optimizer, scheduler, epoch, loss, path, is_best=False):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
    }

    torch.save(checkpoint, path)

    if is_best:
        best_path = path.replace('.pth', '_best.pth')
        torch.save(checkpoint, best_path)
        print(f"保存最佳模型到: {best_path}")


def load_checkpoint(model, optimizer, scheduler, path):
    """加载检查点"""
    if os.path.exists(path):
        checkpoint = torch.load(path, map_location=Config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer and checkpoint['optimizer_state_dict']:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['loss']
        print(f"加载检查点: epoch {checkpoint['epoch']}, loss {best_loss:.4f}")
        return start_epoch, best_loss
    return 0, float('inf')


def train_epoch(model, dataloader, criterion, optimizer, scaler, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    losses_dict = {}

    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')

    for batch_idx, (images, targets) in enumerate(progress_bar):
        images = images.to(Config.DEVICE)
        targets = [{k: v.to(Config.DEVICE) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        # 混合精度训练（如果可用）
        if USE_AMP:
            with autocast():
                outputs = model(images)
                losses = criterion(outputs, targets)
                loss = sum(losses[k] * criterion.weight_dict[k] for k in losses.keys() if k in criterion.weight_dict)
            
            # 反向传播
            scaler.scale(loss).backward()
            
            # 梯度裁剪 - 增加梯度裁剪力度，避免梯度爆炸
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 更新参数
            scaler.step(optimizer)
            scaler.update()
        else:
            # CPU模式：标准训练
            outputs = model(images)
            losses = criterion(outputs, targets)
            loss = sum(losses[k] * criterion.weight_dict[k] for k in losses.keys() if k in criterion.weight_dict)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪 - 增加梯度裁剪力度，避免梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 更新参数
            optimizer.step()

        # 记录损失
        total_loss += loss.item()
        for k, v in losses.items():
            if k not in losses_dict:
                losses_dict[k] = 0
            losses_dict[k] += v.item()

        # 更新进度条
        avg_loss = total_loss / (batch_idx + 1)
        progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})

    avg_loss = total_loss / len(dataloader)
    return avg_loss, {k: v / len(dataloader) for k, v in losses_dict.items()}


def calculate_metrics(predictions, targets, iou_threshold=0.5):
    """计算目标检测评估指标"""
    tp = 0  # 真正例
    fp = 0  # 假正例
    fn = 0  # 假反例
    total_targets = 0
    
    for pred, target in zip(predictions, targets):
        # 获取预测和真实边界框
        pred_boxes = pred['boxes'].cpu().numpy() if torch.is_tensor(pred['boxes']) else pred['boxes']
        pred_scores = pred['scores'].cpu().numpy() if torch.is_tensor(pred['scores']) else pred['scores']
        pred_labels = pred['labels'].cpu().numpy() if torch.is_tensor(pred['labels']) else pred['labels']
        
        target_boxes = target['boxes'].cpu().numpy() if torch.is_tensor(target['boxes']) else target['boxes']
        target_labels = target['labels'].cpu().numpy() if torch.is_tensor(target['labels']) else target['labels']
        
        total_targets += len(target_boxes)
        
        # 如果没有预测但有关注目标，都是FN
        if len(pred_boxes) == 0:
            fn += len(target_boxes)
            continue
            
        # 如果没有关注目标但有预测，都是FP
        if len(target_boxes) == 0:
            fp += len(pred_boxes)
            continue
            
        # 计算IoU矩阵
        iou_matrix = np.zeros((len(pred_boxes), len(target_boxes)))
        for i, pred_box in enumerate(pred_boxes):
            for j, target_box in enumerate(target_boxes):
                # 计算IoU
                x1 = max(pred_box[0], target_box[0])
                y1 = max(pred_box[1], target_box[1])
                x2 = min(pred_box[2], target_box[2])
                y2 = min(pred_box[3], target_box[3])
                
                if x2 < x1 or y2 < y1:
                    iou = 0.0
                else:
                    intersection = (x2 - x1) * (y2 - y1)
                    pred_area = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
                    target_area = (target_box[2] - target_box[0]) * (target_box[3] - target_box[1])
                    union = pred_area + target_area - intersection
                    iou = intersection / union if union > 0 else 0.0
                
                iou_matrix[i, j] = iou
        
        # 使用匈牙利算法匹配预测和真实框
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        
        matched_preds = set()
        matched_targets = set()
        
        for i, j in zip(row_ind, col_ind):
            if iou_matrix[i, j] >= iou_threshold and pred_labels[i] == target_labels[j]:
                tp += 1
                matched_preds.add(i)
                matched_targets.add(j)
        
        # 未匹配的预测是FP
        fp += len(pred_boxes) - len(matched_preds)
        
        # 未匹配的真实目标是FN
        fn += len(target_boxes) - len(matched_targets)
    
    # 计算指标
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = tp / total_targets if total_targets > 0 else 0.0
    
    return {
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
        'total_targets': total_targets,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'accuracy': accuracy
    }


def evaluate(model, dataloader, criterion):
    """评估模型"""
    model.eval()
    total_loss = 0
    losses_dict = {}
    all_predictions = []
    all_targets = []

    progress_bar = tqdm(dataloader, desc='[Eval]')

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(progress_bar):
            images = images.to(Config.DEVICE)
            targets_gpu = [{k: v.to(Config.DEVICE) for k, v in t.items()} for t in targets]

            outputs = model(images)
            losses = criterion(outputs, targets_gpu)

            loss = sum(losses[k] * criterion.weight_dict[k] for k in losses.keys() if k in criterion.weight_dict)

            total_loss += loss.item()
            for k, v in losses.items():
                if k not in losses_dict:
                    losses_dict[k] = 0
                losses_dict[k] += v.item()

            # 收集预测结果用于计算指标
            for i in range(len(images)):
                # 获取预测
                pred_logits = outputs['pred_logits'][i]
                pred_boxes = outputs['pred_boxes'][i]
                
                # 应用softmax获取类别概率
                pred_probs = torch.softmax(pred_logits, dim=-1)
                pred_scores, pred_labels = pred_probs[:, :-1].max(dim=-1)
                
                # 过滤低置信度预测
                keep = pred_scores > 0.5
                if keep.sum() > 0:
                    all_predictions.append({
                        'boxes': pred_boxes[keep],
                        'scores': pred_scores[keep],
                        'labels': pred_labels[keep]
                    })
                else:
                    all_predictions.append({
                        'boxes': torch.zeros((0, 4), device=Config.DEVICE),
                        'scores': torch.zeros((0,), device=Config.DEVICE),
                        'labels': torch.zeros((0,), device=Config.DEVICE, dtype=torch.int64)
                    })
                
                # 保存目标
                all_targets.append({
                    'boxes': targets_gpu[i]['boxes'],
                    'labels': targets_gpu[i]['labels']
                })

            avg_loss = total_loss / (batch_idx + 1)
            progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})

    avg_loss = total_loss / len(dataloader)
    
    # 计算评估指标
    metrics = calculate_metrics(all_predictions, all_targets)
    
    return avg_loss, {k: v / len(dataloader) for k, v in losses_dict.items()}, metrics


def print_training_info(train_loader, val_loader, model):
    """打印训练信息"""
    print("=" * 60)
    print("DETR 道路交通车辆检测模型训练")
    print("=" * 60)
    print(f"设备: {Config.DEVICE}")
    print(f"训练集大小: {len(train_loader.dataset)} 张图像")
    print(f"验证集大小: {len(val_loader.dataset)} 张图像")
    print(f"批次大小: {Config.BATCH_SIZE}")
    print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("=" * 60)


def save_results_to_json(results, filename):
    """保存结果到JSON文件"""
    # 确保results目录存在
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # 转换numpy类型为Python原生类型
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    serializable_results = convert_to_serializable(results)
    
    # 保存到文件
    filepath = os.path.join(results_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"结果已保存到: {filepath}")
    return filepath


def main():
    # 创建输出目录
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    
    # 创建结果目录
    os.makedirs("results", exist_ok=True)

    # 获取数据加载器
    train_loader, val_loader = get_dataloaders()

    # 创建模型
    model = DETR().to(Config.DEVICE)

    # 打印训练信息
    print_training_info(train_loader, val_loader, model)

    # 创建损失函数
    criterion = build_criterion(Config.NUM_CLASSES).to(Config.DEVICE)

    # 创建优化器
    param_dicts = [
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in model.named_parameters()
                    if "backbone" in n and p.requires_grad],
         "lr": Config.LEARNING_RATE * 0.1},
    ]
    optimizer = optim.AdamW(param_dicts, lr=Config.LEARNING_RATE,
                            weight_decay=Config.WEIGHT_DECAY)

    # 创建学习率调度器
    scheduler = CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS)

    # 混合精度训练（如果可用）
    scaler = GradScaler()

    # 加载检查点
    start_epoch = 0
    best_loss = float('inf')
    best_model_path = Config.MODEL_SAVE_PATH.replace('.pth', '_best.pth')
    
    # 存储训练历史
    training_history = {
        'config': {
            'batch_size': Config.BATCH_SIZE,
            'num_epochs': Config.NUM_EPOCHS,
            'learning_rate': Config.LEARNING_RATE,
            'weight_decay': Config.WEIGHT_DECAY,
            'num_classes': Config.NUM_CLASSES,
            'hidden_dim': Config.HIDDEN_DIM,
            'nheads': Config.NHEADS,
            'num_encoder_layers': Config.NUM_ENCODER_LAYERS,
            'num_decoder_layers': Config.NUM_DECODER_LAYERS,
            'dropout': Config.DROPOUT,
            'dim_feedforward': Config.DIM_FEEDFORWARD,
            'img_size': Config.IMG_SIZE,
            'num_queries': Config.NUM_QUERIES,
            'device': str(Config.DEVICE)
        },
        'dataset_info': {
            'train_size': len(train_loader.dataset),
            'val_size': len(val_loader.dataset)
        },
        'epochs': []
    }

    if os.path.exists(best_model_path):
        start_epoch, best_loss = load_checkpoint(
            model, optimizer, scheduler, best_model_path
        )

    # 训练循环
    for epoch in range(start_epoch, Config.NUM_EPOCHS):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{Config.NUM_EPOCHS}")
        print(f"{'=' * 60}")

        # 训练
        train_start_time = time.time()
        train_loss, train_losses = train_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch + 1
        )
        train_time = time.time() - train_start_time

        # 评估
        val_start_time = time.time()
        val_loss, val_losses, val_metrics = evaluate(model, val_loader, criterion)
        val_time = time.time() - val_start_time

        # 更新学习率
        scheduler.step()

        # 记录训练历史
        epoch_data = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_losses': train_losses,
            'val_loss': val_loss,
            'val_losses': val_losses,
            'val_metrics': val_metrics,
            'train_time': train_time,
            'val_time': val_time,
            'learning_rate': scheduler.get_last_lr()[0] if scheduler else Config.LEARNING_RATE
        }
        training_history['epochs'].append(epoch_data)

        # 打印详细损失信息
        print(f"\n训练统计:")
        print(f"  训练时间: {train_time:.1f}s, 验证时间: {val_time:.1f}s")
        print(f"  训练损失: {train_loss:.4f}")
        print(f"  验证损失: {val_loss:.4f}")

        for k, v in train_losses.items():
            print(f"  训练 {k}: {v:.4f}")

        for k, v in val_losses.items():
            print(f"  验证 {k}: {v:.4f}")

        # 打印评估指标
        print(f"\n评估指标:")
        print(f"  精确率 (Precision): {val_metrics['precision']:.4f}")
        print(f"  召回率 (Recall): {val_metrics['recall']:.4f}")
        print(f"  F1分数: {val_metrics['f1_score']:.4f}")
        print(f"  准确率 (Accuracy): {val_metrics['accuracy']:.4f}")
        print(f"  真正例 (TP): {val_metrics['true_positives']}")
        print(f"  假正例 (FP): {val_metrics['false_positives']}")
        print(f"  假反例 (FN): {val_metrics['false_negatives']}")

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_loss,
                Config.MODEL_SAVE_PATH, is_best=True
            )
            print(f"  ✓ 新的最佳模型! 验证损失: {val_loss:.4f}")
        else:
            print(f"  - 当前最佳验证损失: {best_loss:.4f}")

        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = f"{Config.OUTPUT_DIR}checkpoint_epoch_{epoch + 1}.pth"
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_loss,
                checkpoint_path, is_best=False
            )
            print(f"  ✓ 保存检查点到: {checkpoint_path}")

        # 定期保存训练历史
        if (epoch + 1) % 5 == 0:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            history_filename = f"training_history_epoch_{epoch+1}_{timestamp}.json"
            save_results_to_json(training_history, history_filename)

    # 保存最终模型
    save_checkpoint(
        model, optimizer, scheduler, Config.NUM_EPOCHS, val_loss,
        Config.MODEL_SAVE_PATH, is_best=False
    )

    # 保存最终训练结果
    final_results = {
        'training_history': training_history,
        'best_epoch': training_history['epochs'][-1] if training_history['epochs'] else None,
        'best_loss': best_loss,
        'final_metrics': training_history['epochs'][-1]['val_metrics'] if training_history['epochs'] else None
    }
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_filename = f"final_training_results_{timestamp}.json"
    save_results_to_json(final_results, final_filename)

    print(f"\n{'=' * 60}")
    print("训练完成！")
    print(f"最佳验证损失: {best_loss:.4f}")
    print(f"最终评估指标:")
    if training_history['epochs']:
        final_metrics = training_history['epochs'][-1]['val_metrics']
        print(f"  精确率: {final_metrics['precision']:.4f}")
        print(f"  召回率: {final_metrics['recall']:.4f}")
        print(f"  F1分数: {final_metrics['f1_score']:.4f}")
        print(f"  准确率: {final_metrics['accuracy']:.4f}")
    print(f"模型保存到: {Config.OUTPUT_DIR}")
    print(f"结果保存到: results/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
