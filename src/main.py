# 暗图像增强 - 主运行脚本

import os, sys, time, cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from traditional import histogram_equalization, gamma_correction, clahe_enhance
from models import ZeroDCE, ImprovedZeroDCE, count_parameters
from metrics import evaluate_folder, print_results

device = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def list_image_files(directory):
    return sorted(f for f in os.listdir(directory)
                  if os.path.splitext(f)[1].lower() in IMG_EXTS)


def resolve_test_root(data_root=None):
    if data_root is not None:
        return data_root
    for d in ["data/LOL", "data/synthetic"]:
        p = os.path.join(d, "test", "low")
        if os.path.exists(p) and len(list_image_files(p)) > 0:
            return d
    raise FileNotFoundError("无测试数据! python src/gen_data.py")


def check_test_pairing(low_dir, high_dir):
    low_set = set(list_image_files(low_dir))
    high_set = set(list_image_files(high_dir))
    common = low_set & high_set
    only_low = low_set - high_set
    only_high = high_set - low_set
    if only_low or only_high:
        raise FileNotFoundError(
            "测试集文件不匹配! low多余{} high多余{}".format(len(only_low), len(only_high)))
    if len(common) == 0:
        raise FileNotFoundError("测试集无配对: {} <-> {}".format(low_dir, high_dir))
    return sorted(common)


def find_model_path(model_name, seed=42):
    candidates = [
        os.path.join("models", model_name, "seed_{}".format(seed), "best.pth"),
        os.path.join("models", "seed_{}".format(seed), "best.pth"),
        os.path.join("models", "{}_best.pth".format(model_name)),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_model(model, model_path):
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError("模型权重不存在: {}".format(model_path))
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print("  加载: {} (epoch={} PSNR={:.2f})".format(
        model_path, ckpt.get("epoch", "?"), ckpt.get("val_psnr", 0)))
    return model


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
        os.makedirs(out_dir, exist_ok=True)
        for fname in fnames:
            img = cv2.imread(os.path.join(test_low, fname))
            if img is None:
                raise RuntimeError("无法读取: {}".format(fname))
            cv2.imwrite(os.path.join(out_dir, fname), func(img))
        print("  {} OK".format(key))


def run_dl(model, model_path, name, test_low, output, fnames):
    model = load_model(model, model_path)
    model.to(device); model.eval()
    out_dir = os.path.join(output, name)
    os.makedirs(out_dir, exist_ok=True)
    dummy = torch.randn(1, 3, 256, 256).to(device)
    for _ in range(3):
        _ = model.enhance(dummy)
    if device == "cuda":
        torch.cuda.synchronize()
    total_time = 0.0
    with torch.no_grad():
        for fname in fnames:
            img = cv2.imread(os.path.join(test_low, fname))
            if img is None:
                raise RuntimeError("无法读取: {}".format(fname))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(img_rgb / 255.0).float().permute(2, 0, 1).unsqueeze(0).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            out = model.enhance(t)
            if device == "cuda":
                torch.cuda.synchronize()
            total_time += time.time() - t0
            out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out_bgr = cv2.cvtColor(
                np.clip(out_np * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(out_dir, fname), out_bgr)
    print("  参数: {:,}  推理: {:.3f}s/张".format(
        count_parameters(model), total_time / len(fnames)))


def main():
    data_root = resolve_test_root()
    test_low = os.path.join(data_root, "test", "low")
    test_high = os.path.join(data_root, "test", "high")
    fnames = check_test_pairing(test_low, test_high)
    print("数据: {}  测试配对: {} 对".format(data_root, len(fnames)))
    if data_root == "data/synthetic":
        print("注意: 合成数据仅用于代码验证")

    output = "results/images"
    print("1. 传统方法")
    run_traditional(test_low, output, fnames)

    print("2. Zero-DCE")
    p = find_model_path("zerodce")
    if p:
        run_dl(ZeroDCE(), p, "zerodce", test_low, output, fnames)
    else:
        print("  跳过: 未找到模型权重")

    print("3. 改进Zero-DCE")
    p = find_model_path("improved_zerodce")
    if p:
        run_dl(ImprovedZeroDCE(), p, "improved_zerodce", test_low, output, fnames)
    else:
        print("  跳过: 未找到模型权重")

    print("4. 评价")
    method_map = {
        "histogram_eq": "直方图均衡化", "gamma": "Gamma(2.2)",
        "gamma_1.5": "Gamma(1.5)", "gamma_3.0": "Gamma(3.0)",
        "clahe": "CLAHE(2.0)", "clahe_4.0": "CLAHE(4.0)",
        "zerodce": "Zero-DCE", "improved_zerodce": "改进Zero-DCE",
    }
    all_results = []
    for d, name in method_map.items():
        ed = os.path.join(output, d)
        if os.path.exists(ed):
            all_results.append(evaluate_folder(ed, test_high, name))
    print_results(all_results)
    print("完成!")


if __name__ == "__main__":
    main()
