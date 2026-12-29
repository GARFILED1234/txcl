# 暗图像增强 - 数据集下载与准备
# 下载LOL数据集并解压到data目录

import os
import urllib.request
import zipfile
import shutil

def download_lol_dataset():
    # LOL数据集百度网盘链接的替代下载源
    # 使用官方GitHub release链接
    lol_url = "https://github.com/eezkni/LOL/archive/refs/heads/master.zip"
    zip_path = "data/lol_dataset.zip"

    print("正在下载LOL数据集...")
    try:
        urllib.request.urlretrieve(lol_url, zip_path)
        print("下载完成，正在解压...")

        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall("data/")

        # 组织数据到正确目录结构
        # LOL数据集解压后需要整理
        extracted_dir = "data/LOL-master"

        if os.path.exists(extracted_dir):
            # 移动文件到LOL目录的正确位置
            for split in ['train', 'test']:
                for sub in ['low', 'high']:
                    src = os.path.join(extracted_dir, 'our485' if split == 'train' else 'eval15', sub)
                    dst = f'data/LOL/{split}/{sub}'
                    if os.path.exists(src):
                        for f in os.listdir(src):
                            shutil.move(os.path.join(src, f), os.path.join(dst, f))

            # 清理临时文件
            shutil.rmtree(extracted_dir)
            os.remove(zip_path)

        print("数据集准备完成!")

    except Exception as e:
        print(f"下载失败: {e}")
        print("请手动下载LOL数据集放到 data/LOL 目录")
        print("参考: https://daooshee.github.io/BMVC2018website/")

if __name__ == "__main__":
    os.makedirs("data/LOL/train/low", exist_ok=True)
    os.makedirs("data/LOL/train/high", exist_ok=True)
    os.makedirs("data/LOL/test/low", exist_ok=True)
    os.makedirs("data/LOL/test/high", exist_ok=True)
    download_lol_dataset()
