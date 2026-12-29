# 暗图像增强 - 主运行脚本（修复版）
# 修复: 权重缺失报错 + GPU计时同步 + 统一路径

import os
import sys
import time
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from traditional import histogram_equalization, gamma_correction, clahe_enhance
from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from metrics import evaluate_folder, print_results

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def run_traditional(test_low_dir, output_base):
    print('=' * 50)
    print('1. 运行传统方法...')
    methods = [
        ('histogram_eq', '直方图均衡化', histogram_equalization),
        ('gamma', 'Gamma矫正(2.2)', lambda img: gamma_correction(img, 2.2)),
        ('gamma_1.5', 'Gamma矫正(1.5)', lambda img: gamma_correction(img, 1.5)),
        ('gamma_3.0', 'Gamma矫正(3.0)', lambda img: gamma_correction(img, 3.0)),
        ('clahe', 'CLAHE(2.0)', lambda img: clahe_enhance(img, 2.0)),
        ('clahe_4.0', 'CLAHE(4.0)', lambda img: clahe_enhance(img, 4.0)),
    ]
    for key, name, func in methods:
        out_dir = os.path.join(output_base, key)
        os.makedirs(out_dir, exist_ok=True)
        for fname in os.listdir(test_low_dir):
            img = cv2.imread(os.path.join(test_low_dir, fname))
            if img is not None:
                cv2.imwrite(os.path.join(out_dir, fname), func(img))
        print('  {} 完成'.format(name))


def load_model(model, model_path, model_name):
    # 加载模型权重，不存在则报错
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            '模型权重不存在: {}\n'
            '请先运行训练: python src/train.py --model {} --epochs 30'
            .format(model_path, model_name))
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    print('  加载: {} (epoch={}, val_loss={:.4f})'.format(
        model_path, ckpt.get('epoch', '?'), ckpt.get('val_loss', 0)))
    return model


def run_dl_model(model, model_path, model_name, test_low_dir, output_base):
    print('运行 {}...'.format(model_name))
    model = load_model(model, model_path, model_name)
    model.to(device)
    model.eval()

    out_dir = os.path.join(output_base, model_name)
    os.makedirs(out_dir, exist_ok=True)

    total_time = 0
    # GPU预热
    dummy = torch.randn(1, 3, 256, 256).to(device)
    for _ in range(3):
        _ = model.enhance(dummy)
    if device == 'cuda':
        torch.cuda.synchronize()

    with torch.no_grad():
        for fname in os.listdir(test_low_dir):
            img = cv2.imread(os.path.join(test_low_dir, fname))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(img_rgb / 255.0).float()
            t = t.permute(2, 0, 1).unsqueeze(0).to(device)

            if device == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            out = model.enhance(t)
            if device == 'cuda':
                torch.cuda.synchronize()
            total_time += time.time() - t0

            out = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out = np.clip(out * 255, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(out_dir, fname),
                        cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

    n = len(os.listdir(test_low_dir))
    avg_time = total_time / n if n else 0
    print('  参数量: {:,}  平均推理: {:.4f}s/张'.format(
        count_parameters(model), avg_time))
    return avg_time


def main():
    # 默认使用合成数据
    data_root = 'data/synthetic'
    test_low = os.path.join(data_root, 'test', 'low')
    test_high = os.path.join(data_root, 'test', 'high')
    output = 'results/images'

    # 兼容旧路径
    if not os.path.exists(test_low):
        test_low = 'data/LOL/test/low'
        test_high = 'data/LOL/test/high'

    if not os.path.exists(test_low) or len(os.listdir(test_low)) == 0:
        print('错误: 没有测试数据!')
        print('请先运行: python src/gen_data.py 生成合成数据')
        return

    # 检查模型权重
    required_models = {
        'models/zerodce_best.pth': 'Zero-DCE',
        'models/improved_zerodce_best.pth': '改进Zero-DCE',
    }
    missing = [p for p in required_models if not os.path.exists(p)]
    if missing:
        print('错误: 以下模型权重缺失，请先训练:')
        for m in missing:
            print('  {} -> python src/train.py --model {} --epochs 30'.format(
                m, 'zerodce' if 'zerodce' in m else 'improved_zerodce'))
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
        'gamma': 'Gamma矫正(2.2)',
        'gamma_1.5': 'Gamma矫正(1.5)',
        'gamma_3.0': 'Gamma矫正(3.0)',
        'clahe': 'CLAHE(2.0)',
        'clahe_4.0': 'CLAHE(4.0)',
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
