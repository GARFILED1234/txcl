# 暗图像增强 - 训练脚本
# 改进版使用 L1+SSIM loss，无需VGG感知损失

import os
import sys
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from losses import ZeroDCELoss
from dataset import LowLightDataset


def ssim_loss_fn(img1, img2, window_size=11):
    # 简化SSIM loss: 1 - SSIM
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    kernel = torch.ones(3, 1, window_size, window_size) / (window_size ** 2)
    kernel = kernel.to(img1.device)

    mu1 = nn.functional.conv2d(img1, kernel, groups=3, padding=window_size // 2)
    mu2 = nn.functional.conv2d(img2, kernel, groups=3, padding=window_size // 2)

    sigma1_sq = nn.functional.conv2d(img1 * img1, kernel, groups=3, padding=window_size // 2) - mu1 ** 2
    sigma2_sq = nn.functional.conv2d(img2 * img2, kernel, groups=3, padding=window_size // 2) - mu2 ** 2
    sigma12 = nn.functional.conv2d(img1 * img2, kernel, groups=3, padding=window_size // 2) - mu1 * mu2

    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return 1 - torch.mean(ssim_map)


def train_model(model_type='zerodce', data_root='data/LOL', epochs=100,
                batch_size=8, lr=1e-4, image_size=256, device='cpu'):
    train_dataset = LowLightDataset(
        low_dir=os.path.join(data_root, 'train', 'low'),
        high_dir=os.path.join(data_root, 'train', 'high'),
        image_size=image_size, is_train=True
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)

    if model_type == 'zerodce':
        model = ZeroDCE().to(device)
        use_gt = False
    elif model_type == 'improved_zerodce':
        model = ImprovedZeroDCE().to(device)
        use_gt = True
    else:
        raise ValueError('未知模型类型: {}'.format(model_type))

    print('模型: {}  参数量: {:,}'.format(model_type, count_parameters(model)))

    # Zero-DCE用原始损失，改进版用L1+SSIM
    if use_gt:
        l1_loss = nn.L1Loss()
    else:
        criterion = ZeroDCELoss().to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    os.makedirs('models', exist_ok=True)

    best_loss = float('inf')
    print('开始训练...')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc='Epoch {}/{}'.format(epoch, epochs), leave=False)

        for low, high, _ in pbar:
            low = low.to(device)
            high = high.to(device) if use_gt else None
            optimizer.zero_grad()

            A = model(low)
            enhanced = model.enhance(low, A)

            if use_gt:
                loss = l1_loss(enhanced, high) + 0.5 * ssim_loss_fn(enhanced, high)
            else:
                loss, _ = criterion(enhanced, low, A)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': '{:.4f}'.format(loss.item())})

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print('Epoch {}/{} - Loss: {:.4f}'.format(epoch, epochs, avg_loss))

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': best_loss,
            }, 'models/{}_best.pth'.format(model_type))

        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'loss': avg_loss,
            }, 'models/{}_epoch{}.pth'.format(model_type, epoch))

    print('训练完成! 最佳loss: {:.6f}'.format(best_loss))
    return model


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='zerodce',
                        choices=['zerodce', 'improved_zerodce'])
    parser.add_argument('--data_root', type=str, default='data/LOL')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
        print('CUDA不可用, 使用CPU')

    train_model(args.model, args.data_root, args.epochs,
                args.batch_size, args.lr, args.image_size, args.device)
