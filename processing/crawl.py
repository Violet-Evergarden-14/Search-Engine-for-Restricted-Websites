# -*- coding: utf-8 -*-
"""并发 BFS 爬虫：从种子站点抓取限定域名内的全部网页，产出语料库。

产出（写入 data/ 目录）：
    all_urls.json  全部抓到的 URL 列表
    text_ruc.pkl   {url: {title, body, anchor}}，即后续建索引的输入

种子站点来自仓库根 config.json 的 seeds 字段（未配置时回退到内置 RUC 种子）。

用法：
    python crawl.py
"""

import json
import pickle
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from url_normalize import url_normalize

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
CONFIG_JSON = ROOT / 'config.json'

# 内置种子：人民大学各学院网站（config.json 未配置 seeds 时使用）
DEFAULT_SEEDS = [
    'http://pd.ruc.edu.cn/',
    'http://sph.ruc.edu.cn/',
    'https://clr.ruc.edu.cn/',
    'http://dis.ruc.edu.cn/',
    'http://dsdj.ruc.edu.cn/',
    'http://scsce.ruc.edu.cn/',
    'http://isbd.ruc.edu.cn/',
    'http://sis.ruc.edu.cn/',
    'http://info.ruc.edu.cn/',
    'http://www.phys.ruc.edu.cn/',
    'http://psy.ruc.edu.cn/',
    'http://guoxue.ruc.edu.cn/',
    'https://envi.ruc.edu.cn/',
    'http://ai.ruc.edu.cn/',
    'https://gsai.ruc.edu.cn/',
    'https://clr.ruc.edu.cn/zwwz/',
]

# 二进制/压缩/样式脚本等非网页资源直接丢弃
illegal_ends = ('.pdf', '.jpg', '.jpeg', '.png', '.gif', '.bmp',
                '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
                '.css', '.js', '.zip', '.rar', '.7z', '.mp4', '.mp3')

workers = 8
timeout = 10
retry_times = 3


def get_seeds():
    """种子站点：config.json 的 seeds 字段优先，缺省用内置 RUC 种子"""
    try:
        cfg = json.loads(CONFIG_JSON.read_text(encoding='utf-8'))
        seeds = [s.strip() for s in cfg.get('seeds', []) if s.strip()]
        if seeds:
            return seeds
    except Exception:
        pass
    return DEFAULT_SEEDS


def crawl_all_links(html_doc, url):
    """提取页面内全部链接并标准化"""
    all_links = set()
    try:
        soup = BeautifulSoup(html_doc, 'html.parser')
    except Exception:
        return all_links
    for anchor in soup.find_all('a'):
        href = anchor.attrs.get('href')
        if href is None or href == '':
            continue
        if not href.startswith('http'):
            href = urljoin(url, href)
        try:
            all_links.add(url_normalize(href))
        except Exception:
            pass
    return all_links


def get_html(url, headers=None, timeout=None):
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or 'utf-8'
        return r.text
    except Exception:
        return None


def check_legal(url):
    """只保留种子域名下的页面，且不是二进制资源"""
    if urlparse(url).path.lower().endswith(illegal_ends):
        return False
    return any(url.startswith(seed) for seed in get_seeds())


def extract_parts(html_doc):
    """拆出 标题 / 正文（剔除链接文字）/ 链接文字 三部分"""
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


def js_redirect(html_doc, url):
    """部分站点用 JS 跳转（window.location.href=...），无链接时兜底"""
    m = re.search(r"window\.location\.href='([^']+)'", html_doc)
    if m:
        return urljoin(url, m.group(1))
    return None


def get_page_data(url):
    """抓取单个页面：返回 (url, 链接集合, title, body, anchor)，带重试"""
    headers = {'user-agent': 'my-app/0.0.1'}
    html_doc = None
    for attempt in range(retry_times):
        html_doc = get_html(url, headers, timeout)
        if html_doc is not None and html_doc != '':
            break
        time.sleep(0.5 * (attempt + 1))
    if html_doc is None or html_doc == '':
        return url, set(), None, None, None
    links = crawl_all_links(html_doc, url)
    if len(links) == 0:
        target = js_redirect(html_doc, url)
        if target is not None:
            links = {url_normalize(target.split('#')[0])}
    title, body, anchor = extract_parts(html_doc)
    return url, links, title, body, anchor


def web_crawler(input_urls):
    """BFS 爬取：8 线程并发，产出 all_urls.json + text_ruc.pkl"""
    queue = []
    all_urlset = set()
    for url in input_urls:
        if url not in all_urlset:
            queue.append(url)
            all_urlset.add(url)

    url_dict = {}
    count = 0
    while len(queue) > 0:
        batch, queue = queue[:workers * 8], queue[workers * 8:]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(get_page_data, u) for u in batch]
            for fut in as_completed(futures):
                url, url_sets, title, body, anchor = fut.result()
                count = count + 1
                if count % 500 == 0:
                    print(f'crawled {count} pages, queue: {len(queue)}, texts: {len(url_dict)}')
                if body is not None:
                    url_dict[url] = {'title': title, 'body': body, 'anchor': anchor}
                for new_url in url_sets:
                    if new_url not in all_urlset and check_legal(new_url):
                        queue.append(new_url)
                        all_urlset.add(new_url)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / 'all_urls.json', 'w', encoding='utf-8') as f:
        json.dump(sorted(all_urlset), f, ensure_ascii=False)
    with open(DATA_DIR / 'text_ruc.pkl', 'wb') as f:
        pickle.dump(url_dict, f)
    print(f'done: {len(all_urlset)} urls, {len(url_dict)} texts')


if __name__ == '__main__':
    web_crawler(get_seeds())
