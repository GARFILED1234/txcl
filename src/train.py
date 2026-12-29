# 暗图像增强 - 训练脚本（最终版）
# 修复: 独立训练/验证集 + 验证PSNR/SSIM + 保存历史 + 多种子支持

import os
import sys
import time
import json
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from losses import ssim_loss_fn
from dataset import LowLightDataset, _FilteredDataset
from metrics import calculate_psnr, calculate_ssim
import numpy as np
import cv2


def validate_full(model, loader, device):
    # 验证: 计算val_loss + PSNR + SSIM
    model.eval()
    l1 = nn.L1Loss()
    total_loss, total_psnr, total_ssim = 0, 0, 0
    count = 0

    with torch.no_grad():
        for low, high, _ in loader:
            low, high = low.to(device), high.to(device)
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            total_loss += loss.item()

            # 逐张计算PSNR/SSIM
            for i in range(enhanced.size(0)):
                enh_np = enhanced[i].cpu().permute(1, 2, 0).numpy()
                gt_np = high[i].cpu().permute(1, 2, 0).numpy()
                enh_bgr = cv2.cvtColor(
                    np.clip(enh_np * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                gt_bgr = cv2.cvtColor(
                    np.clip(gt_np * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                total_psnr += calculate_psnr(enh_bgr, gt_bgr)
                total_ssim += calculate_ssim(enh_bgr, gt_bgr)
                count += 1

    return total_loss / len(loader), total_psnr / count, total_ssim / count


def train_model(model_type='zerodce', data_root='data/synthetic', epochs=30,
                batch_size=8, lr=1e-4, image_size=256, device='cpu',
                val_ratio=0.15, seed=42):
    # 设置随机种子
    torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed(seed)

    train_dir = os.path.join(data_root, 'train')
    train_low = os.path.join(train_dir, 'low')
    train_high = os.path.join(train_dir, 'high')

    # 创建独立的训练/验证集
    all_files = sorted(set(os.listdir(train_low)) & set(os.listdir(train_high)))
    if len(all_files) == 0:
        raise FileNotFoundError('训练目录中没有配对图像')

    import random as _random
    _random.seed(seed)
    _random.shuffle(all_files)
    val_count = max(1, int(len(all_files) * val_ratio))
    val_files = set(all_files[:val_count])
    train_files = set(all_files[val_count:])

    train_dataset = _FilteredDataset(train_low, train_high, train_files,
                                     image_size, is_train=True)
    val_dataset = _FilteredDataset(train_low, train_high, val_files,
                                   image_size, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    print('训练集: {}  验证集: {}  批次大小: {}'.format(
        len(train_dataset), len(val_dataset), batch_size))

    # 创建模型
    if model_type == 'zerodce':
        model = ZeroDCE().to(device)
    elif model_type == 'improved_zerodce':
        model = ImprovedZeroDCE().to(device)
    else:
        raise ValueError('未知模型类型: {}'.format(model_type))

    print('模型: {}  参数量: {:,}'.format(model_type, count_parameters(model)))
    print('损失函数: L1 + 0.5*SSIM')

    l1_loss = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    os.makedirs('models', exist_ok=True)

    best_val_psnr = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [],
               'val_psnr': [], 'val_ssim': []}

    print('开始训练 (seed={})...'.format(seed))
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
        val_loss, val_psnr, val_ssim = validate_full(model, val_loader, device)

        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_psnr'].append(val_psnr)
        history['val_ssim'].append(val_ssim)

        print('Epoch {}/{}  Train: {:.4f}  Val: {:.4f}  PSNR: {:.2f}  SSIM: {:.4f}'.format(
            epoch, epochs, train_loss, val_loss, val_psnr, val_ssim))

        # 按PSNR保存最佳
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save({
                'epoch': epoch, 'seed': seed,
                'model_state_dict': model.state_dict(),
                'train_loss': train_loss, 'val_loss': val_loss,
                'val_psnr': val_psnr, 'val_ssim': val_ssim,
            }, 'models/{}_best.pth'.format(model_type))
            print('  -> 最佳模型 (PSNR={:.2f}dB)'.format(val_psnr))

        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch, 'seed': seed,
                'model_state_dict': model.state_dict(),
                'train_loss': train_loss, 'val_loss': val_loss,
                'val_psnr': val_psnr, 'val_ssim': val_ssim,
            }, 'models/{}_epoch{}.pth'.format(model_type, epoch))

    # 保存训练历史
    with open('models/{}_history.json'.format(model_type), 'w') as f:
        json.dump(history, f)

    print('训练完成! 最佳PSNR: {:.2f}dB (seed={})'.format(best_val_psnr, seed))
    return model, history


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
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeat', type=int, default=1,
                        help='多次重复实验取均值')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
        print('CUDA不可用，使用CPU')

    all_histories = []
    for i in range(args.repeat):
        seed = args.seed + i
        print('')
        print('=' * 50)
        print('重复实验 {}/{} (seed={})'.format(i + 1, args.repeat, seed))
        print('=' * 50)
        _, history = train_model(args.model, args.data_root, args.epochs,
                                  args.batch_size, args.lr, args.image_size,
                                  args.device, seed=seed)
        all_histories.append(history)

    if args.repeat > 1:
        print('')
        print('=' * 50)
        print('多次实验统计:')
        final_psnrs = [h['val_psnr'][-1] for h in all_histories]
        print('验证PSNR: {:.2f} +- {:.2f} dB'.format(
            np.mean(final_psnrs), np.std(final_psnrs)))
