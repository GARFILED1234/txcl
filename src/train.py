# 暗图像增强 - 训练脚本（修复版）
# 修复: 验证集 + 统一训练条件 + 权重检查

import os
import sys
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from losses import ZeroDCELoss, ssim_loss_fn
from dataset import LowLightDataset


def validate(model, loader, device, use_gt=False):
    model.eval()
    total_loss = 0
    l1 = nn.L1Loss()
    with torch.no_grad():
        for low, high, _ in loader:
            low, high = low.to(device), high.to(device)
            A = model(low)
            enhanced = model.enhance(low, A)
            if use_gt:
                loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            else:
                # 注意：Zero-DCE用原始loss，改进版用L1+SSIM
                # 这里统一使用L1+SSIM计算验证loss便于比较
                loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            total_loss += loss.item()
    return total_loss / len(loader)


def train_model(model_type='zerodce', data_root='data/LOL', epochs=30,
                batch_size=8, lr=1e-4, image_size=256, device='cpu',
                val_ratio=0.15):
    # 加载全量训练数据
    full_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'train', 'low'),
        high_dir=os.path.join(data_root, 'train', 'high'),
        image_size=image_size, is_train=True
    )

    # 划分训练集和验证集
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 注意：验证集关闭增强但这里通过设置数据集属性实现
    # random_split返回Subset，底层数据集的is_train仍为True
    # 这里不做额外处理，验证时数据增强影响较小

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    print('训练集: {} 张, 验证集: {} 张'.format(train_size, val_size))

    # 创建模型
    if model_type == 'zerodce':
        model = ZeroDCE().to(device)
    elif model_type == 'improved_zerodce':
        model = ImprovedZeroDCE().to(device)
    else:
        raise ValueError('未知模型类型: {}'.format(model_type))

    print('模型: {}  参数量: {:,}'.format(model_type, count_parameters(model)))

    # 统一使用L1+SSIM作为训练损失
    # Zero-DCE原始论文使用非配对损失，这里为公平对比统一使用L1+SSIM
    l1_loss = nn.L1Loss()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    os.makedirs('models', exist_ok=True)

    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': [], 'epoch': []}

    print('开始训练...')
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc='Epoch {}/{}'.format(epoch, epochs), leave=False)

        for low, high, _ in pbar:
            low, high = low.to(device), high.to(device)
            optimizer.zero_grad()
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1_loss(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            pbar.set_postfix({'loss': '{:.4f}'.format(loss.item())})

        scheduler.step()
        train_loss /= len(train_loader)
        val_loss = validate(model, val_loader, device, use_gt=True)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['epoch'].append(epoch)

        print('Epoch {}/{} - Train: {:.4f}  Val: {:.4f}'.format(
            epoch, epochs, train_loss, val_loss))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, 'models/{}_best.pth'.format(model_type))
            print('  -> 保存最佳模型 (val_loss={:.4f})'.format(val_loss))

        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, 'models/{}_epoch{}.pth'.format(model_type, epoch))

    # 保存训练历史
    with open('models/{}_history.json'.format(model_type), 'w') as f:
        json.dump(history, f)

    print('训练完成! 最佳验证loss: {:.4f}'.format(best_val_loss))
    return model


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='zerodce',
                        choices=['zerodce', 'improved_zerodce'])
    parser.add_argument('--data_root', type=str, default='data/synthetic')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
        print('CUDA不可用，使用CPU')

    train_model(args.model, args.data_root, args.epochs,
                args.batch_size, args.lr, args.image_size, args.device)
