import hashlib
import json
import os
import uuid
from datetime import datetime, timezone


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_pairs(low_dir, high_dir, filenames):
    digest = hashlib.sha256()
    for name in sorted(filenames):
        digest.update(name.encode("utf-8"))
        digest.update(sha256_file(os.path.join(low_dir, name)).encode("ascii"))
        digest.update(sha256_file(os.path.join(high_dir, name)).encode("ascii"))
    return digest.hexdigest()


def hash_pairs_from_digests(filenames, pair_digests):
    digest = hashlib.sha256()
    for name in sorted(filenames):
        pair = pair_digests.get(name)
        if not pair or not pair.get("low_sha256") or not pair.get("high_sha256"):
            raise RuntimeError("实验 manifest 缺少测试图片哈希: {}".format(name))
        digest.update(name.encode("utf-8"))
        digest.update(pair["low_sha256"].encode("ascii"))
        digest.update(pair["high_sha256"].encode("ascii"))
    return digest.hexdigest()


def build_manifest(data_root, test_low, test_high, test_files, seed,
                   method_dirs, method_labels, model_info, output_root):
    inputs = {}
    for name in test_files:
        inputs[name] = {
            "low_sha256": sha256_file(os.path.join(test_low, name)),
            "high_sha256": sha256_file(os.path.join(test_high, name)),
        }
    methods = {}
    for directory, label in method_labels.items():
        if directory not in method_dirs:
            continue
        folder = os.path.join(output_root, directory)
        outputs = {}
        for name in test_files:
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                raise FileNotFoundError("方法 {} 缺少输出: {}".format(label, name))
            outputs[name] = sha256_file(path)
        methods[directory] = {"label": label, "files": outputs}
    return {
        "schema_version": 2,
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": os.path.abspath(data_root),
        "seed": int(seed),
        "test_count": len(test_files),
        "test_files": list(test_files),
        "inputs": inputs,
        "methods": methods,
        "models": model_info,
    }


def save_manifest(manifest, config_path="results/experiment_config.json"):
    os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
    temporary = config_path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, config_path)
    archive_dir = os.path.join(os.path.dirname(config_path) or ".", "runs")
    os.makedirs(archive_dir, exist_ok=True)
    archive_path = os.path.join(archive_dir, manifest["run_id"] + ".json")
    with open(archive_path, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)


def load_and_validate_manifest(data_root, test_low, test_high, test_files,
                               output_root="results/images",
                               config_path="results/experiment_config.json"):
    if not os.path.isfile(config_path):
        raise FileNotFoundError("缺少实验配置，请先运行 python src/main.py")
    with open(config_path, "r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 2:
        raise RuntimeError("实验配置版本过旧，请重新运行 python src/main.py")
    if manifest.get("data_root") != os.path.abspath(data_root):
        raise RuntimeError("实验数据集路径与当前数据集不一致")
    if manifest.get("test_files") != list(test_files) or manifest.get("test_count") != len(test_files):
        raise RuntimeError("测试集文件清单与实验配置不一致")
    for name in test_files:
        expected = manifest.get("inputs", {}).get(name)
        if not expected:
            raise RuntimeError("实验配置缺少输入文件记录: {}".format(name))
        if sha256_file(os.path.join(test_low, name)) != expected["low_sha256"]:
            raise RuntimeError("低光照测试图片已变化: {}".format(name))
        if sha256_file(os.path.join(test_high, name)) != expected["high_sha256"]:
            raise RuntimeError("GT 测试图片已变化: {}".format(name))
    for model_key, model in manifest.get("models", {}).items():
        checkpoint = model.get("checkpoint")
        if not checkpoint or not os.path.isfile(checkpoint):
            raise RuntimeError("模型 {} 的权重文件不存在".format(model_key))
        if sha256_file(checkpoint) != model.get("checkpoint_sha256"):
            raise RuntimeError("模型 {} 的权重文件已变化".format(model_key))
        history_path = model.get("history_path")
        history_sha = model.get("history_sha256")
        if history_path and history_sha:
            if not os.path.isfile(history_path):
                raise RuntimeError("模型 {} 的训练历史文件不存在: {}".format(model_key, history_path))
            if sha256_file(history_path) != history_sha:
                raise RuntimeError("模型 {} 的训练历史文件已变化".format(model_key))
    for directory, info in manifest.get("methods", {}).items():
        folder = os.path.join(output_root, directory)
        expected_files = info.get("files", {})
        if sorted(expected_files) != list(test_files):
            raise RuntimeError("方法 {} 的输出文件清单不完整".format(directory))
        for name, digest in expected_files.items():
            path = os.path.join(folder, name)
            if not os.path.isfile(path) or sha256_file(path) != digest:
                raise RuntimeError("方法 {} 的结果缺失或已被修改: {}".format(directory, name))
    return manifest
