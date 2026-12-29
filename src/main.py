# 暗图像增强 - 主运行脚本

import os
import sys
import time
import argparse
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from traditional import histogram_equalization, gamma_correction, clahe_enhance
from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from metrics import evaluate_folder, print_results
from common import resolve_data_root, check_data_pairing
from experiment_utils import sha256_file, hash_pairs, build_manifest, save_manifest

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
device = "cuda" if torch.cuda.is_available() else "cpu"


def find_model_path(model_name, seed=42):
    candidates = [
        os.path.join("models", model_name, "seed_{}".format(seed), "best.pth"),
        os.path.join("models", "{}_best.pth".format(model_name)),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_model(model, model_path, expected_seed, expected_data_root):
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError("模型权重不存在: {}".format(model_path))
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("权重文件格式不正确: {}".format(model_path))
    checkpoint_type = ckpt.get("model_type")
    model_types = {"ZeroDCE": "zerodce", "ImprovedZeroDCE": "improved_zerodce"}
    class_name = model.__class__.__name__
    if class_name not in model_types:
        raise ValueError("不支持的模型类型: {}".format(class_name))
    expected_type = model_types[class_name]
    if checkpoint_type is None:
        raise ValueError("旧权重缺少 model_type 元数据，请重新训练生成新权重: {}".format(model_path))
    if checkpoint_type != expected_type:
        raise ValueError("权重模型类型不匹配: {} != {}".format(checkpoint_type, expected_type))
    if ckpt.get("seed") != expected_seed:
        raise ValueError("权重 seed 与当前实验不一致: {} != {}".format(ckpt.get("seed"), expected_seed))
    training_config = ckpt.get("config")
    if not isinstance(training_config, dict) or training_config.get("data_root") != os.path.abspath(expected_data_root):
        raise ValueError("权重缺少训练数据元信息，或训练数据集与当前实验不一致，请重新训练")
    train_low = os.path.join(expected_data_root, "train", "low")
    train_high = os.path.join(expected_data_root, "train", "high")
    train_files = training_config.get("train_files", [])
    val_files = training_config.get("val_files", [])
    if not train_files or not val_files:
        raise ValueError("权重缺少训练/验证文件清单，请重新训练")
    if hash_pairs(train_low, train_high, train_files) != training_config.get("train_pairs_sha256"):
        raise ValueError("当前训练集内容与模型训练时不一致，请重新训练")
    if hash_pairs(train_low, train_high, val_files) != training_config.get("val_pairs_sha256"):
        raise ValueError("当前验证集内容与模型训练时不一致，请重新训练")
    model.load_state_dict(ckpt["model_state_dict"])
    print("  加载: {} (epoch={} PSNR={:.2f})".format(
        model_path, ckpt.get("epoch", "?"), ckpt.get("val_psnr", 0)))
    return model, ckpt


def prepare_output_dir(output_dir):
    # 只清理当前方法目录中的旧图片，避免旧结果混入评价
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(output_dir):
        path = os.path.join(output_dir, fname)
        if os.path.isfile(path) and os.path.splitext(fname)[1].lower() in IMG_EXTS:
            os.remove(path)


def run_traditional(test_low, output, fnames):
    methods = [
        ("histogram_eq", histogram_equalization),
        ("gamma", lambda img: gamma_correction(img, 2.2)),
        ("gamma_1.5", lambda img: gamma_correction(img, 1.5)),
        ("gamma_3.0", lambda img: gamma_correction(img, 3.0)),
        ("clahe", lambda img: clahe_enhance(img, 2.0)),
        ("clahe_4.0", lambda img: clahe_enhance(img, 4.0)),
    ]
    for key, func in methods:
        out_dir = os.path.join(output, key)
        prepare_output_dir(out_dir)
        for fname in fnames:
            img = cv2.imread(os.path.join(test_low, fname))
            if img is None:
                raise RuntimeError("无法读取: {}".format(fname))
            result = func(img)
            if result is None or not cv2.imwrite(os.path.join(out_dir, fname), result):
                raise RuntimeError("结果保存失败: {}".format(fname))
        print("  {} OK".format(key))


def run_dl(model, model_path, name, test_low, output, fnames, expected_seed, expected_data_root):
    model, checkpoint = load_model(model, model_path, expected_seed, expected_data_root)
    model.to(device)
    model.eval()
    out_dir = os.path.join(output, name)
    prepare_output_dir(out_dir)
    first_img = cv2.imread(os.path.join(test_low, fnames[0]))
    if first_img is None:
        raise RuntimeError("无法读取预热图片: {}".format(fnames[0]))
    first_rgb = cv2.cvtColor(first_img, cv2.COLOR_BGR2RGB)
    warmup = torch.from_numpy(first_rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = model.enhance(warmup)
    if device == "cuda":
        torch.cuda.synchronize()
    total_time = 0.0
    with torch.no_grad():
        for fname in fnames:
            img = cv2.imread(os.path.join(test_low, fname))
            if img is None:
                raise RuntimeError("无法读取: {}".format(fname))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(img_rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            out = model.enhance(tensor)
            if device == "cuda":
                torch.cuda.synchronize()
            total_time += time.perf_counter() - start
            out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out_bgr = cv2.cvtColor(
                np.clip(out_np * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(os.path.join(out_dir, fname), out_bgr):
                raise RuntimeError("结果保存失败: {}".format(fname))
    avg_time = total_time / len(fnames)
    print("  参数: {:,}  推理: {:.3f}s/张".format(count_parameters(model), avg_time))
    return {"checkpoint": os.path.abspath(model_path),
            "checkpoint_sha256": sha256_file(model_path),
            "history_path": os.path.join(os.path.dirname(os.path.abspath(model_path)), "history.json"),
            "history_sha256": sha256_file(os.path.join(os.path.dirname(os.path.abspath(model_path)), "history.json")) if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(model_path)), "history.json")) else None
                if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(model_path)), "history.json")) else None,
            "model_type": checkpoint["model_type"], "seed": checkpoint.get("seed"),
            "epoch": checkpoint.get("epoch"), "val_psnr": checkpoint.get("val_psnr"),
            "val_ssim": checkpoint.get("val_ssim"), "training_config": checkpoint.get("config", {}),
            "parameters": count_parameters(model), "inference_seconds_per_image": avg_time}


def main(data_root=None, seed=42):
    data_root = resolve_data_root(data_root, "test")
    test_low = os.path.join(data_root, "test", "low")
    test_high = os.path.join(data_root, "test", "high")
    fnames = check_data_pairing(test_low, test_high, min_pairs=1)
    print("数据: {}  测试配对: {} 对".format(data_root, len(fnames)))
    if data_root == "data/synthetic":
        print("注意: 合成数据仅用于代码验证")

    output = "results/images"
    print("1. 传统方法")
    run_traditional(test_low, output, fnames)
    generated_methods = {
        "histogram_eq", "gamma", "gamma_1.5", "gamma_3.0", "clahe", "clahe_4.0"
    }
    print("2. Zero-DCE")
    path = find_model_path("zerodce", seed)
    model_info = {}
    if path:
        model_info["zerodce"] = run_dl(ZeroDCE(), path, "zerodce", test_low, output, fnames, seed, data_root)
        generated_methods.add("zerodce")
    else:
        prepare_output_dir(os.path.join(output, "zerodce"))
        print("  跳过: 未找到模型权重（已清理旧结果）")
    print("3. 改进Zero-DCE")
    path = find_model_path("improved_zerodce", seed)
    if path:
        model_info["improved_zerodce"] = run_dl(ImprovedZeroDCE(), path, "improved_zerodce", test_low, output, fnames, seed, data_root)
        generated_methods.add("improved_zerodce")
    else:
        prepare_output_dir(os.path.join(output, "improved_zerodce"))
        print("  跳过: 未找到模型权重（已清理旧结果）")

    print("4. 评价")
    method_map = {
        "histogram_eq": "直方图均衡化", "gamma": "Gamma(2.2)",
        "gamma_1.5": "Gamma(1.5)", "gamma_3.0": "Gamma(3.0)",
        "clahe": "CLAHE(2.0)", "clahe_4.0": "CLAHE(4.0)",
        "zerodce": "Zero-DCE", "improved_zerodce": "改进Zero-DCE",
    }
    all_results = []
    for directory, name in method_map.items():
        enhanced_dir = os.path.join(output, directory)
        if directory in generated_methods:
            all_results.append(evaluate_folder(
                enhanced_dir, test_high, name, expected_files=fnames))
    print_results(all_results)
    method_labels = {
        "histogram_eq": "直方图均衡化", "gamma": "Gamma(2.2)",
        "gamma_1.5": "Gamma(1.5)", "gamma_3.0": "Gamma(3.0)",
        "clahe": "CLAHE(2.0)", "clahe_4.0": "CLAHE(4.0)",
        "zerodce": "Zero-DCE", "improved_zerodce": "改进Zero-DCE",
    }
    manifest = build_manifest(data_root, test_low, test_high, fnames, seed,
                              generated_methods, method_labels, model_info, output)
    save_manifest(manifest)
    print("实验配置: results/experiment_config.json")
    print("本次运行编号: {}".format(manifest["run_id"]))
    print("完成!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data_root, args.seed)
