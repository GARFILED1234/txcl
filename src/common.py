# 暗图像增强 - 通用实验工具

import os

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def list_image_files(directory):
    if not os.path.isdir(directory):
        raise FileNotFoundError("目录不存在: {}".format(directory))
    return sorted(
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f))
        and os.path.splitext(f)[1].lower() in IMG_EXTS
    )


def resolve_data_root(data_root, split="train"):
    # 显式路径必须有效，不静默切换
    if data_root is not None:
        low_dir = os.path.join(data_root, split, "low")
        if not os.path.isdir(low_dir):
            raise FileNotFoundError("指定数据路径无效: {}".format(low_dir))
        return data_root
    for candidate in ["data/LOL", "data/synthetic"]:
        low_dir = os.path.join(candidate, split, "low")
        if os.path.isdir(low_dir) and len(list_image_files(low_dir)) > 0:
            return candidate
    raise FileNotFoundError("无{}数据! 请准备 data/LOL 或运行 python src/gen_data.py".format(split))


def check_data_pairing(low_dir, high_dir, min_pairs=1):
    low_set = set(list_image_files(low_dir))
    high_set = set(list_image_files(high_dir))
    only_low = sorted(low_set - high_set)
    only_high = sorted(high_set - low_set)
    if only_low or only_high:
        raise FileNotFoundError(
            "文件不匹配! low多余{}个 high多余{}个. low示例:{} high示例:{}".format(
                len(only_low), len(only_high), only_low[:3], only_high[:3]))
    common = sorted(low_set & high_set)
    if len(common) < min_pairs:
        raise ValueError("配对图像不足: 需要至少{}对, 当前{}对".format(min_pairs, len(common)))
    return common
