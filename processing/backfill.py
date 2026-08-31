# -*- coding: utf-8 -*-
"""回填工具：对已有的 all_urls.json 抓取全部页面，提取 {title, body, anchor} → data/text_ruc.pkl

适用场景：手头只有 URL 列表（如早期爬虫只存了链接没有正文），需要补齐正文语料。

用法：
    python backfill.py            # 读取 data/all_urls.json，产出 data/text_ruc.pkl
"""

import json
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
URLS_JSON = DATA_DIR / 'all_urls.json'
TEXT_PKL = DATA_DIR / 'text_ruc.pkl'

H = {'user-agent': 'my-app/0.0.1'}
WORKERS = 8
RETRY_TIMES = 3
TIMEOUT = 10


def extract_parts(html_doc):
    """拆出 标题 / 正文（剔除链接文字）/ 链接文字"""
    soup = BeautifulSoup(html_doc, 'html.parser')
    t = soup.title
    title = re.sub(r'\s+', ' ', t.get_text()).strip() if t else ''
    anchor = ' '.join(a.get_text(' ', strip=True) for a in soup.find_all('a'))
    for a in soup.find_all('a'):            # 链接文字从正文中剔除
        a.decompose()
    raw = soup.get_text()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    body = '\n'.join(lines).lstrip('﻿')
    return title, body, anchor


def get_page(url):
    """抓取单个页面（带重试），失败返回空三件套"""
    for attempt in range(RETRY_TIMES):
        try:
            r = requests.get(url, headers=H, timeout=TIMEOUT)
            r.raise_for_status()
            r.encoding = r.apparent_encoding or 'utf-8'
            if r.text:
                return extract_parts(r.text)
            return ('', '', '')
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return ('', '', '')


if __name__ == '__main__':
    with open(URLS_JSON, 'r', encoding='utf-8') as f:
        doc_urls = json.load(f)
    print('pages to backfill:', len(doc_urls))

    pages = {}
    count = 0
    queue = list(doc_urls)
    while len(queue) > 0:
        batch, queue = queue[:WORKERS * 8], queue[WORKERS * 8:]
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            future_map = {executor.submit(get_page, u): u for u in batch}
            for fut in as_completed(future_map):
                url = future_map[fut]
                title, body, anchor = fut.result()
                pages[url] = {'title': title, 'body': body, 'anchor': anchor}
                count = count + 1
                if count % 1000 == 0:
                    print(f'backfilled {count}/{len(doc_urls)}', flush=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(TEXT_PKL, 'wb') as f:
        pickle.dump(pages, f)
    print(f'done: {len(pages)} pages -> {TEXT_PKL}')
