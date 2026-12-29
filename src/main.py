# 暗图像增强 - 主运行脚本
# 运行推理 + 评价

import os
import sys
import time
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from traditional import histogram_equalization, gamma_correction, clahe_enhance
from models import ZeroDCE, ImprovedZeroDCE
from metrics import evaluate_folder, print_results

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def run_traditional(test_low_dir, output_base):
    print('=' * 50)
    print('运行传统方法...')
    methods = [
        ('histogram_eq', '直方图均衡化', histogram_equalization),
        ('gamma', 'Gamma矫正', lambda img: gamma_correction(img, 2.2)),
        ('clahe', 'CLAHE', lambda img: clahe_enhance(img, 2.0)),
    ]
    for key, name, func in methods:
        out_dir = os.path.join(output_base, key)
        os.makedirs(out_dir, exist_ok=True)
        for fname in os.listdir(test_low_dir):
            img = cv2.imread(os.path.join(test_low_dir, fname))
            if img is not None:
                cv2.imwrite(os.path.join(out_dir, fname), func(img))
        print('  {} 完成'.format(name))


def run_dl_model(model, model_path, model_name, test_low_dir, output_base):
    print('运行 {}...'.format(model_name))
    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state_dict'])
        print('  加载权重: epoch={}'.format(ckpt.get('epoch', '?')))
    else:
        print('  警告: 未找到 {}'.format(model_path))

    model.to(device)
    model.eval()
    out_dir = os.path.join(output_base, model_name)
    os.makedirs(out_dir, exist_ok=True)

    total_time = 0
    with torch.no_grad():
        for fname in os.listdir(test_low_dir):
            img = cv2.imread(os.path.join(test_low_dir, fname))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(img_rgb / 255.0).float()
            t = t.permute(2, 0, 1).unsqueeze(0).to(device)

            t0 = time.time()
            out = model.enhance(t)
            total_time += time.time() - t0

            out = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out = np.clip(out * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out_dir, fname),
                        cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

    n = len(os.listdir(test_low_dir))
    print('  平均推理时间: {:.4f}s/张'.format(total_time / n if n else 0))


def main():
    test_low = 'data/LOL/test/low'
    test_high = 'data/LOL/test/high'
    output = 'results/images'

    if not os.path.exists(test_low) or len(os.listdir(test_low)) == 0:
        print('错误: 没有测试数据! 请先运行: python src/gen_data.py')
        return

    # 1. 传统方法
    run_traditional(test_low, output)

    # 2. Zero-DCE
    run_dl_model(ZeroDCE(), 'models/zerodce_best.pth', 'zerodce', test_low, output)

    # 3. 改进Zero-DCE
    run_dl_model(ImprovedZeroDCE(), 'models/improved_zerodce_best.pth',
                 'improved_zerodce', test_low, output)

    # 4. 评价
    print('')
    print('=' * 50)
    print('计算评价指标...')

    all_results = []
    method_map = {
        'histogram_eq': '直方图均衡化',
        'gamma': 'Gamma矫正',
        'clahe': 'CLAHE',
        'zerodce': 'Zero-DCE',
        'improved_zerodce': '改进Zero-DCE',
    }
    for dir_name, display_name in method_map.items():
        enhanced_dir = os.path.join(output, dir_name)
        if os.path.exists(enhanced_dir):
            r = evaluate_folder(enhanced_dir, test_high, display_name)
            all_results.append(r)

    print_results(all_results)
    print('')
    print('完成!')


if __name__ == '__main__':
    main()
