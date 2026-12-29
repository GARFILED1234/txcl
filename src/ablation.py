# 暗图像增强 - 消融实验脚本
# 对比各改进模块的贡献

import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import CBAM, MultiScaleDilatedConv, count_parameters
from metrics import calculate_psnr, calculate_ssim
from losses import ZeroDCELoss, ImprovedLoss

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# 消融实验变体
class ZeroDCE_CBAM(nn.Module):
    # Zero-DCE + 仅CBAM注意力
    def __init__(self, curve_iterations=8):
        super().__init__()
        self.curve_iterations = curve_iterations
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.cbam = CBAM(32)
        self.conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv7 = nn.Conv2d(64, 3 * curve_iterations, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))
        f4 = self.cbam(f4)
        f5 = self.relu(self.conv5(torch.cat([f3, f4], dim=1)))
        f6 = self.relu(self.conv6(torch.cat([f2, f5], dim=1)))
        A = torch.tanh(self.conv7(torch.cat([f1, f6], dim=1)))
        return A

    def enhance(self, x, A=None):
        if A is None:
            A = self.forward(x)
        A_split = torch.split(A, 3, dim=1)
        enhanced = x
        for i in range(self.curve_iterations):
            enhanced = enhanced + A_split[i] * enhanced * (1 - enhanced)
        return enhanced


class ZeroDCE_MSDC(nn.Module):
    # Zero-DCE + 仅多尺度空洞卷积
    def __init__(self, curve_iterations=8):
        super().__init__()
        self.curve_iterations = curve_iterations
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.msdc = MultiScaleDilatedConv(32, 32)
        self.conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv7 = nn.Conv2d(64, 3 * curve_iterations, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))
        f4 = self.msdc(f4)
        f5 = self.relu(self.conv5(torch.cat([f3, f4], dim=1)))
        f6 = self.relu(self.conv6(torch.cat([f2, f5], dim=1)))
        A = torch.tanh(self.conv7(torch.cat([f1, f6], dim=1)))
        return A

    def enhance(self, x, A=None):
        if A is None:
            A = self.forward(x)
        A_split = torch.split(A, 3, dim=1)
        enhanced = x
        for i in range(self.curve_iterations):
            enhanced = enhanced + A_split[i] * enhanced * (1 - enhanced)
        return enhanced


def run_ablation_experiment(test_low_dir, test_high_dir, output_dir):
    # 消融实验: 逐步添加改进模块
    os.makedirs(output_dir, exist_ok=True)

    variants = [
        ('base', 'Zero-DCE基准'),
        ('cbam', 'Zero-DCE + CBAM'),
        ('msdc', 'Zero-DCE + 空洞卷积'),
        ('both', 'Zero-DCE + CBAM + 空洞卷积'),
    ]

    models = {}
    for key, _ in variants:
        if key == 'base':
            from models import ZeroDCE
            models[key] = ZeroDCE().to(device)
        elif key == 'cbam':
            models[key] = ZeroDCE_CBAM().to(device)
        elif key == 'msdc':
            models[key] = ZeroDCE_MSDC().to(device)
        elif key == 'both':
            # 不带复合loss的改进版
            from models import ImprovedZeroDCE
            models[key] = ImprovedZeroDCE().to(device)

    results = []
    for key, name in variants:
        model = models[key]
        params = count_parameters(model)
        print(f'\n{name}: 参数量 = {params:,}')

        # 加载对应模型权重
        model_path = f'models/ablation_{key}.pth'
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f'  加载权重: {model_path}')
        else:
            print(f'  警告: 未找到权重 {model_path}')

        model.eval()

        out_dir = os.path.join(output_dir, key)
        os.makedirs(out_dir, exist_ok=True)

        psnr_list = []
        ssim_list = []
        times = []

        with torch.no_grad():
            for fname in os.listdir(test_low_dir):
                img = cv2.imread(os.path.join(test_low_dir, fname))
                if img is None:
                    continue
                high_path = os.path.join(test_high_dir, fname)
                gt = cv2.imread(high_path) if os.path.exists(high_path) else None

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_tensor = torch.from_numpy(img_rgb / 255.0).float()
                img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(device)

                t0 = time.time()
                enhanced = model.enhance(img_tensor)
                elapsed = time.time() - t0
                times.append(elapsed)

                enhanced = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
                enhanced = np.clip(enhanced * 255, 0, 255).astype(np.uint8)
                enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(out_dir, fname), enhanced_bgr)

                if gt is not None:
                    psnr_list.append(calculate_psnr(enhanced_bgr, gt))
                    ssim_list.append(calculate_ssim(enhanced_bgr, gt))

        result = {
            'name': name,
            'params': params,
            'psnr': np.mean(psnr_list) if psnr_list else 0,
            'ssim': np.mean(ssim_list) if ssim_list else 0,
            'time': np.mean(times),
        }
        results.append(result)
        print(f'  PSNR: {result[\"psnr\"]:.2f}, SSIM: {result[\"ssim\"]:.4f}, '
              f'推理时间: {result[\"time\"]*1000:.2f}ms')

    return results


def print_ablation_table(results):
    # 打印消融实验对比表
    print('\n' + '=' * 80)
    print('消融实验结果')
    print('=' * 80)
    print(f'{\"变体\":<30} {\"参数量\":<12} {\"PSNR\":<10} {\"SSIM\":<10} {\"推理时间(ms)\"}')
    print('-' * 80)

    baseline = results[0]
    for r in results:
        psnr_delta = ''
        ssim_delta = ''
        if r != baseline:
            if r['psnr'] > baseline['psnr']:
                psnr_delta = f' +{r[\"psnr\"] - baseline[\"psnr\"]:.2f}'
            if r['ssim'] > baseline['ssim']:
                ssim_delta = f' +{r[\"ssim\"] - baseline[\"ssim\"]:.4f}'

        psnr_str = f'{r[\"psnr\"]:.2f}{psnr_delta}'
        ssim_str = f'{r[\"ssim\"]:.4f}{ssim_delta}'
        print(f'{r[\"name\"]:<30} {r[\"params\"]:>10,}  {psnr_str:<10} {ssim_str:<10} '
              f'{r[\"time\"]*1000:.2f}')
    print('=' * 80)


if __name__ == '__main__':
    test_low = 'data/LOL/test/low'
    test_high = 'data/LOL/test/high'

    if os.path.exists(test_low) and len(os.listdir(test_low)) > 0:
        results = run_ablation_experiment(test_low, test_high, 'results/ablation')
        print_ablation_table(results)
    else:
        print('测试数据不存在，请先下载数据集')
