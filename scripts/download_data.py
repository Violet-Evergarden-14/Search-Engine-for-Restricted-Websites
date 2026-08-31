# -*- coding: utf-8 -*-
"""从 GitHub Releases 一键下载语料数据文件到 data/ 目录。

需要文件（由 processing/ 流水线构建，作为 Release 附件分发）：
    text_ruc.pkl            语料正文（约 71MB）
    weight_matrix_ruc.pkl   索引与权重矩阵（约 187MB）

用法：
    python download_data.py              # 下载到仓库根 data/
    python download_data.py --dir xxx    # 下载到指定目录
"""

import argparse
import json
import sys
from pathlib import Path

import requests

REPO = 'Violet-Evergarden-14/Search-Engine-for-Restricted-Websites'
API_LATEST = f'https://api.github.com/repos/{REPO}/releases/latest'
TARGETS = ('text_ruc.pkl', 'weight_matrix_ruc.pkl')


def fetch_release():
    """获取最新 Release 的资源列表（name + browser_download_url）"""
    r = requests.get(API_LATEST, timeout=30)
    if r.status_code == 404:
        sys.exit('仓库还没有 Release。请先在 GitHub 上创建 Release，'
                 '并附上 text_ruc.pkl / weight_matrix_ruc.pkl 两个附件。')
    r.raise_for_status()
    data = r.json()
    assets = {a['name']: a['browser_download_url']
              for a in data.get('assets', []) if a['name'] in TARGETS}
    return data.get('tag_name', ''), assets


def download(url, dest: Path):
    """流式下载并显示进度"""
    print(f'  下载 {dest.name} ...', flush=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        done = 0
        with open(dest, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f'\r  {dest.name}: {done / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB',
                          end='', flush=True)
    print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='下载语料数据文件到指定目录')
    parser.add_argument('--dir', default=None,
                        help='目标目录（默认仓库根 data/）')
    args = parser.parse_args()

    data_dir = Path(args.dir) if args.dir else Path(__file__).resolve().parent.parent / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    tag, assets = fetch_release()
    print(f'找到 Release: {tag}，可用资源: {", ".join(assets.keys()) or "（无）"}')
    if not assets:
        sys.exit('Release 中没有找到数据附件，请检查 Release 是否上传了 pkl 文件。')

    for name, url in assets.items():
        dest = data_dir / name
        if dest.exists():
            print(f'  {name} 已存在，跳过（如需覆盖请先删除）')
            continue
        download(url, dest)
    print('完成。数据文件已就绪，可启动 web/ 服务。')
