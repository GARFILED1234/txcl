# 暗图像增强 - 快速评价
# 与main.py使用相同的数据选择和严格评价逻辑

import os
import sys
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve_data_root, check_data_pairing
from metrics import evaluate_folder, print_results

METHODS = {
    "histogram_eq": "直方图均衡化",
    "gamma": "Gamma矫正(2.2)",
    "gamma_1.5": "Gamma矫正(1.5)",
    "gamma_3.0": "Gamma矫正(3.0)",
    "clahe": "CLAHE(2.0)",
    "clahe_4.0": "CLAHE(4.0)",
    "zerodce": "Zero-DCE",
    "improved_zerodce": "改进Zero-DCE",
}


def main(data_root=None):
    data_root = resolve_data_root(data_root, "test")
    test_high = os.path.join(data_root, "test", "high")
    test_low = os.path.join(data_root, "test", "low")
    expected_files = check_data_pairing(test_low, test_high, min_pairs=1)
    print("数据: {}  评价图片: {} 对".format(data_root, len(expected_files)))
    config_path = os.path.join("results", "experiment_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError("缺少实验配置，请先运行 python src/main.py")
    with open(config_path, "r", encoding="utf-8") as f:
        experiment = json.load(f)
    if experiment.get("data_root") != os.path.abspath(data_root) or experiment.get("test_count") != len(expected_files) or experiment.get("test_files") != list(expected_files):
        raise RuntimeError("实验配置与当前数据集不一致，请重新运行 python src/main.py")
    results = []
    configured_methods = set(experiment.get("methods", []))
    for directory, name in METHODS.items():
        if name not in configured_methods:
            continue
        enhanced_dir = os.path.join("results/images", directory)
        if os.path.isdir(enhanced_dir):
            results.append(evaluate_folder(
                enhanced_dir, test_high, name, expected_files=expected_files))
    if not results:
        raise FileNotFoundError("没有可评价的结果，请先运行 python src/main.py")
    print_results(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=None)
    args = parser.parse_args()
    main(args.data_root)
