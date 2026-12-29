# 暗图像增强 - 训练脚本
# 修复: 完整随机种子 + 种子隔离保存 + 重新加载最佳权重 + 统一超参

import os
import sys
import json
import time
import random
import numpy as np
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
import cv2


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def validate_full(model, loader, device):
    model.eval()
    l1 = nn.L1Loss()
    total_loss, total_psnr, total_ssim, count = 0, 0, 0, 0
    with torch.no_grad():
        for low, high, _ in loader:
            low, high = low.to(device), high.to(device)
            A = model(low)
            enhanced = model.enhance(low, A)
            loss = l1(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            total_loss += loss.item()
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


def train_model(model_type, data_root, epochs=30, batch_size=8,
                lr=1e-4, image_size=256, device='cpu', val_ratio=0.15, seed=42):

    set_seed(seed)

    # 独立训练/验证集
    train_dir = os.path.join(data_root, 'train')
    train_low = os.path.join(train_dir, 'low')
    train_high = os.path.join(train_dir, 'high')
    all_files = sorted(set(os.listdir(train_low)) & set(os.listdir(train_high)))
    if len(all_files) == 0:
        raise FileNotFoundError('训练目录无配对图像')
    rng = random.Random(seed)
    rng.shuffle(all_files)
    val_count = max(1, int(len(all_files) * val_ratio))
    val_files = set(all_files[:val_count])
    train_files = set(all_files[val_count:])

    train_dataset = _FilteredDataset(
        train_low, train_high, train_files, image_size, is_train=True)
    val_dataset = _FilteredDataset(
        train_low, train_high, val_files, image_size, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    print('训练集: {}  验证集: {}  种子: {}'.format(
        len(train_dataset), len(val_dataset), seed))

    if model_type == 'zerodce':
        model = ZeroDCE().to(device)
    elif model_type == 'improved_zerodce':
        model = ImprovedZeroDCE().to(device)
    else:
        raise ValueError('未知模型: {}'.format(model_type))

    print('模型: {}  参数量: {:,}'.format(model_type, count_parameters(model)))
    print('损失: L1 + 0.5*SSIM | 学习率: {} | 轮数: {}'.format(lr, epochs))

    l1_loss = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 按种子隔离保存目录
    save_dir = os.path.join('models', 'seed_{}'.format(seed))
    os.makedirs(save_dir, exist_ok=True)

    best_val_psnr = 0
    best_state_dict = None
    best_epoch = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [],
               'val_psnr': [], 'val_ssim': []}

    print('训练中...')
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

        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # 保存最佳模型
    torch.save({
        'epoch': best_epoch, 'seed': seed,
        'model_state_dict': best_state_dict,
        'val_psnr': best_val_psnr, 'val_ssim': history['val_ssim'][best_epoch - 1],
        'config': {'model_type': model_type, 'epochs': epochs,
                   'batch_size': batch_size, 'lr': lr, 'image_size': image_size},
    }, os.path.join(save_dir, 'best.pth'))

    # 保存最后一轮（可继续训练）
    torch.save({
        'epoch': epochs, 'seed': seed,
        'model_state_dict': model.state_dict(),
    }, os.path.join(save_dir, 'last.pth'))

    # 保存训练历史
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f)

    # 重新加载最佳权重到模型
    model.load_state_dict(best_state_dict)

    print('完成! 最佳: epoch={} PSNR={:.2f}dB (种子={})'.format(
        best_epoch, best_val_psnr, seed))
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
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'

    results = []
    for i in range(args.repeat):
        seed = args.seed + i
        print('')
        print('=' * 50)
        print('实验 {}/{} (seed={})'.format(i + 1, args.repeat, seed))
        print('=' * 50)
        _, history = train_model(args.model, args.data_root, args.epochs,
                                  args.batch_size, args.lr, args.image_size,
                                  args.device, seed=seed)
        results.append(history)

    if args.repeat > 1:
        final_psnrs = [h['val_psnr'][-1] for h in results]
        print('')
        print('多次实验统计: PSNR = {:.2f} +- {:.2f} dB'.format(
            np.mean(final_psnrs), np.std(final_psnrs)))
