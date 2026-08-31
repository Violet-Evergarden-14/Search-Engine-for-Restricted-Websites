# -*- coding: utf-8 -*-
"""检索评测：加载 weight_matrix_ruc.pkl + text_ruc.pkl，对查询返回 top-20 URL。

对应课程作业 homework_v6 的检索逻辑（服务器端验证版）：
词 + 年份 + 月日合并词元 + bigram + 短语加分（对 body）+ 覆盖率惩罚。
v6：去掉列表页降权（LIST_PENALTY=1.0，服务器实测有害）。

用法：
    python evaluate.py                       # 跑内置自测查询
    python evaluate.py "任意查询词"          # 检索指定查询
"""

import json
import math
import pickle
import re
import sys
from pathlib import Path

import jieba

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
TEXT_PKL = DATA_DIR / 'text_ruc.pkl'
IDX_PKL = DATA_DIR / 'weight_matrix_ruc.pkl'

# 与 build_index.py 保持一致的参数
TITLE_WEIGHT = 3.0
ANCHOR_WEIGHT = 1.0
YEAR_WEIGHT = 3.0
MMD_WEIGHT = 3.0
BIGRAM_WEIGHT = 1.0    # bigram 分数权重，可调
PHRASE_WEIGHT = 3.0    # 短语包含加分：查询子串在正文（body）中出现 → 分数 ×3
COVERAGE_EXP = 1.0     # 覆盖率惩罚：查询词（含年份）与月日合并词元都应出现在文档中，
                       # 覆盖率 = 命中的查询词数 / 查询词总数，分数 × coverage^COVERAGE_EXP
TOP_N = 20             # 评测要求：返回前 20 条


def char_bigrams(text):
    """字符二元组（仅中文和数字）"""
    chars = [c for c in text if '一' <= c <= '鿿' or c.isdigit()]
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def extract_mmd(text):
    """月日合并词元：1月8日 / 01-08 / 1/8 → 0108"""
    md = []
    for m in re.finditer(r'(?<![\d])(\d{1,2})[月\-/](\d{1,2})日?', text):
        md.append(m.group(1).zfill(2) + m.group(2).zfill(2))
    return md


def load_index():
    """加载权重矩阵 + 正文（短语加分需要扫描 body）"""
    with open(IDX_PKL, 'rb') as f:
        idx = pickle.load(f)
    with open(TEXT_PKL, 'rb') as f:
        text = pickle.load(f)

    bad_markers = ('404', '不存在', '未找到页面', '没有找到')
    bodies, titles = {}, {}
    for url in sorted(text):
        body = text[url]['body']
        if len(body) < 50 or any(m in body for m in bad_markers):
            continue
        bodies[url] = body
        titles[url] = (text[url]['title'] or '').strip()

    return idx, bodies, titles


def get_query_scores(query, weight_matrix_dict, bigram_matrix, n):
    """多通道打分：词级（含年份）/ 月日合并词元 / bigram"""
    # 全模式分词：默认切分 + 搜索引擎模式，扩大召回
    tokens = [w.strip() for w in jieba.lcut(query) if len(w.strip()) > 1]
    tokens += [w.strip() for w in jieba.cut_for_search(query) if len(w.strip()) > 1]
    tokens = list(set(tokens))
    mmd_tokens = extract_mmd(query)                  # 月日合并词元（查询侧）：1月8日 → 0108
    scores = {}
    # 词级分数（年份/普通词，年份吃 YEAR_WEIGHT）
    for word in tokens:
        value = weight_matrix_dict.get(word)
        if value is None:
            continue
        boost = YEAR_WEIGHT if (len(word) == 4 and word.isdigit()) else 1.0
        w_q = (1 + math.log10(tokens.count(word))) * math.log10(1.0 * n / len(value)) * boost
        for obj in value:
            scores[obj.docid] = scores.get(obj.docid, 0.0) + w_q * obj.weight
    # 月日合并词元分数
    for dt in mmd_tokens:
        value = weight_matrix_dict.get(dt)
        if value is None:
            continue
        w_q = MMD_WEIGHT * math.log10(1.0 * n / len(value))
        for obj in value:
            scores[obj.docid] = scores.get(obj.docid, 0.0) + w_q * obj.weight
    # bigram 分数（查询的字符二元组）
    for bg in set(char_bigrams(query)):
        value = bigram_matrix.get(bg)
        if value is None:
            continue
        w_q = math.log10(1.0 * n / len(value))
        for obj in value:
            scores[obj.docid] = scores.get(obj.docid, 0.0) + BIGRAM_WEIGHT * w_q * obj.weight
    return tokens, mmd_tokens, scores


def evaluate(query, idx, bodies, doc_urls):
    weight_matrix_dict, bigram_matrix, n = idx['weight_matrix_dict'], idx['bigram_matrix'], idx['n']
    tokens, mmd_tokens, scores = get_query_scores(query, weight_matrix_dict, bigram_matrix, n)

    # 查询词覆盖率惩罚：每个查询词（含年份）与月日合并词元都应出现在文档中
    # （基于倒排表统计命中数，无需扫正文；"的地得"等单字已被分词过滤）
    cov_terms = tokens + mmd_tokens
    presence = {}
    denom = 0
    for t in set(cov_terms):
        value = weight_matrix_dict.get(t)
        if value is None:
            continue
        denom = denom + 1
        for obj in value:
            presence[obj.docid] = presence.get(obj.docid, 0) + 1
    if denom > 0:
        for docid in list(scores):
            coverage = presence.get(docid, 0) / denom
            scores[docid] = scores[docid] * (coverage ** COVERAGE_EXP)

    # 短语包含加分：查询（去标点）作为子串出现在正文 body 中 → 极可能是答案
    # （只对 body 判断，链接文字里出现的短语不算——上一篇/下一篇不再泄漏）
    q_clean = re.sub(r'[\s“”"\'（）()，。,.、:：;；!！?？-]', '', query)
    if q_clean:
        for docid in list(scores):
            if q_clean in bodies[doc_urls[docid]]:
                scores[docid] *= PHRASE_WEIGHT

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    urls = [doc_urls[d].split('#')[0] for d, _ in ranked[:TOP_N]]   # 去 #锚点，统一 URL 格式
    if len(urls) < TOP_N:                                           # 不足 20 条补齐
        fill = [u for u in doc_urls if u not in urls]
        urls += fill[:TOP_N - len(urls)]
        if len(urls) < TOP_N:
            urls += [doc_urls[0]] * (TOP_N - len(urls))
    return urls[:TOP_N]


if __name__ == '__main__':
    print('loading index...', flush=True)
    idx, bodies, titles = load_index()
    doc_urls = idx['doc_urls']
    print(f'index ready: docs={idx["n"]}, vocab={len(idx["weight_matrix_dict"])}\n')

    queries = sys.argv[1:] or ['2014年1月8日团体赛', '水业战略论坛',
                               '2019年10月14日学院调研', '编写机器学习笔记的优秀毕业生']
    for q in queries:
        print(q, '->')
        for u in evaluate(q, idx, bodies, doc_urls)[:5]:
            print('   ', u)
        print()
