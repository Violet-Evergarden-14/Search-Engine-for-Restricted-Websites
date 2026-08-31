# -*- coding: utf-8 -*-
"""v6 索引构建：text_ruc.pkl → 词倒排索引 + bigram 索引 + TF-IDF 权重矩阵 → weight_matrix_ruc.pkl

对应课程作业 homework_v6 的处理源码（服务器端验证版）。
v6 = v5 去掉列表页降权（LIST_PENALTY=1.0）与链接文字降权（ANCHOR_WEIGHT=1.0）
依据：服务器实测 v3/v4（带这两个机制）低于 v2，说明它们在 TA 答案集上有害。
保留：标题×3、年份×3、月日合并词元（MMD）×3、bigram、短语加分、覆盖率惩罚（EXP=1.0）。

用法：
    python build_index.py            # 读取 data/text_ruc.pkl，产出 data/weight_matrix_ruc.pkl
"""

import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import jieba

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
TEXT_PKL = DATA_DIR / 'text_ruc.pkl'
IDX_PKL = DATA_DIR / 'weight_matrix_ruc.pkl'

# ============ 权重参数（v6 定稿） ============
TITLE_WEIGHT = 3.0    # 标题加权：标题里出现的词，权重 ×3
ANCHOR_WEIGHT = 1.0   # 链接文字加权：v6 恢复全权重（服务器实测 ×0.2 有害，TA 答案可能依赖链接文字）
YEAR_WEIGHT = 3.0     # 年份加权：4 位数字（年份）权重 ×3
MMD_WEIGHT = 3.0      # 月日合并词元加权：1月8日 / 01-08 / 1/8 → 0108，权重 ×3

# 404 页面管理：过滤含错误标记的页面（CMS 错误页可能返回 200，只能靠内容识别）
BAD_MARKERS = ('404', '不存在', '未找到页面', '没有找到')


class Posting(object):
    """倒排表条目：docid + 词频"""

    def __init__(self, docid, tf=0):
        self.docid = docid
        self.tf = tf

    def __repr__(self):
        return "<docid: %d, tf: %d>" % (self.docid, self.tf)


class Weight(object):
    """权重矩阵条目：docid + 权重"""

    def __init__(self, docid, weight=0.0):
        self.docid = docid
        self.weight = weight

    def __repr__(self):
        return "<docid: %d, weight: %.2lf>" % (self.docid, self.weight)


def term_boost(term):
    """词级加权的通用系数：4 位数字 → 年份，给大权重"""
    if len(term) == 4 and term.isdigit():
        return YEAR_WEIGHT
    return 1.0


def extract_mmd(text):
    """月日合并词元：2014年1月8日 / 2014-01-08 / 2014/1/8 → 0108
    （前面不能是数字，避免把年份里的数字吃掉）"""
    md = []
    for m in re.finditer(r'(?<![\d])(\d{1,2})[月\-/](\d{1,2})日?', text):
        md.append(m.group(1).zfill(2) + m.group(2).zfill(2))
    return md


def char_bigrams(text):
    """字符二元组（仅中文和数字），用于拼写碎片/未登录词兜底召回"""
    chars = [c for c in text if '一' <= c <= '鿿' or c.isdigit()]
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def load_text():
    """读取 text_ruc.pkl，404 过滤 → doc_urls / titles / bodies / anchors"""
    with open(TEXT_PKL, 'rb') as f:
        text = pickle.load(f)

    doc_urls = []
    titles = {}
    bodies = {}
    anchors = {}
    for url in sorted(text):
        body = text[url]['body']
        if len(body) < 50:
            continue
        if any(m in body for m in BAD_MARKERS):
            continue
        doc_urls.append(url)
        titles[url] = text[url]['title'].strip()
        bodies[url] = body
        anchors[url] = text[url]['anchor']
    n = len(doc_urls)
    print('valid docs:', n, '/', len(text))
    print('空标题（用首行兜底）:', sum(1 for u in doc_urls if not titles[u]))
    return n, doc_urls, titles, bodies, anchors


def get_inverted_index_dic_new(n, titles, bodies, anchors):
    """词倒排索引：正文×1 + 标题×3 + 链接文字×1（v6 不再降权） + 年份/月日合并词元加权"""
    inverted_index_dict = defaultdict(list)
    for idx, url in enumerate(doc_urls):
        tf = Counter()
        for word in jieba.lcut(bodies[url]):
            word = word.strip()
            if len(word) > 1:
                tf[word] += term_boost(word)              # 正文词：年份加权
        for word in jieba.lcut(titles[url]):
            word = word.strip()
            if len(word) > 1:
                tf[word] += term_boost(word) * TITLE_WEIGHT   # 标题词：年份×标题双加权
        for word in jieba.lcut(anchors[url]):
            word = word.strip()
            if len(word) > 1:
                tf[word] += term_boost(word) * ANCHOR_WEIGHT   # 链接文字：全权重
        for d in extract_mmd(bodies[url] + titles[url]):       # 月日合并词元
            tf[d] += MMD_WEIGHT
        for word, cnt in tf.items():
            inverted_index_dict[word].append(Posting(idx, cnt))
        if (idx + 1) % 2000 == 0:
            print(f'word tokenized {idx + 1} / {n}, vocab: {len(inverted_index_dict)}')
    return inverted_index_dict


def get_bigram_index(n, titles, bodies):
    """bigram 索引：字符二元组（body + title，不含链接文字）"""
    bigram_index = defaultdict(list)
    for idx, url in enumerate(doc_urls):
        tf = Counter(char_bigrams(bodies[url] + titles[url]))
        for bg, cnt in tf.items():
            bigram_index[bg].append(Posting(idx, cnt))
        if (idx + 1) % 2000 == 0:
            print(f'bigram scanned {idx + 1} / {n}, vocab: {len(bigram_index)}')
    return bigram_index


def get_weight_matrix(n, inverted_index_dict):
    """词权重矩阵：TF-IDF（tf 用 1+log(tf)，tf<1 时压到 0 永不为负）"""
    weight_matrix_dict = dict()
    idf_dict = {}
    for word in inverted_index_dict:
        value = []
        w_idf = math.log10(1.0 * n / len(inverted_index_dict[word]))
        idf_dict[word] = w_idf
        for posting in inverted_index_dict[word]:
            w_tf = max(1 + math.log10(posting.tf), 0.0)
            value.append(Weight(posting.docid, w_idf * w_tf))
        weight_matrix_dict[word] = value
    return weight_matrix_dict, idf_dict


def get_bigram_weight_matrix(n, bigram_index):
    """bigram 权重矩阵：同样 TF-IDF"""
    bigram_matrix = dict()
    for bg in bigram_index:
        w_idf = math.log10(1.0 * n / len(bigram_index[bg]))
        bigram_matrix[bg] = [Weight(p.docid, max(1 + math.log10(p.tf), 0.0) * w_idf)
                             for p in bigram_index[bg]]
    return bigram_matrix


def normalization(weight_matrix_dict, n):
    """向量归一化：每个文档的权重向量长度归一，保证打分跨文档可比"""
    len_list = [0.0] * n
    for value in weight_matrix_dict.values():
        for obj in value:
            len_list[obj.docid] += obj.weight ** 2
    len_list = [obj ** 0.5 for obj in len_list]
    for value in weight_matrix_dict.values():
        for obj in value:
            obj.weight /= len_list[obj.docid]
    return weight_matrix_dict


if __name__ == '__main__':
    n, doc_urls, titles, bodies, anchors = load_text()

    print('\n== 词倒排索引 ==')
    inverted_index_dict = get_inverted_index_dic_new(n, titles, bodies, anchors)
    print('word vocab size:', len(inverted_index_dict))

    print('\n== bigram 索引 ==')
    bigram_index = get_bigram_index(n, titles, bodies)
    print('bigram vocab size:', len(bigram_index))

    print('\n== 权重矩阵 ==')
    weight_matrix_dict, idf_dict = get_weight_matrix(n, inverted_index_dict)
    weight_matrix_dict = normalization(weight_matrix_dict, n)
    bigram_matrix = get_bigram_weight_matrix(n, bigram_index)
    bigram_matrix = normalization(bigram_matrix, n)

    # 存盘：词矩阵 + bigram 矩阵（均纯元组）+ doc_urls + n
    with open(IDX_PKL, 'wb') as f:
        pickle.dump({'weight_matrix_dict': {word: [(w.docid, w.weight) for w in value]
                                            for word, value in weight_matrix_dict.items()},
                     'bigram_matrix': {bg: [(w.docid, w.weight) for w in value]
                                       for bg, value in bigram_matrix.items()},
                     'idf_dict': idf_dict,
                     'doc_urls': doc_urls, 'n': n}, f)
    print('saved', IDX_PKL, ': word vocab', len(weight_matrix_dict),
          ', bigram vocab', len(bigram_matrix), ', docs', n)
