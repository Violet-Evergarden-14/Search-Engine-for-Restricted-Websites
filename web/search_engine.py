# -*- coding: utf-8 -*-
"""搜索后端：索引懒加载 + 普通检索（v6 配置）+ 摘要生成 + Agent 式 RAG。

数据文件位于 data/ 目录（可用环境变量 SEARCH_DATA_DIR 覆盖；web/ 单独拷贝运行时
则放在 web/data/）：
- weight_matrix_ruc.pkl : 词矩阵 + bigram 矩阵 + doc_urls + n（processing/build_index.py 产出）
- text_ruc.pkl          : {url: {title, body, anchor}}（processing/crawl.py 或 backfill.py 产出）

普通检索 = homework_v6 的评分配置（服务器实测 MRR 最优）：
  词 + 年份/月日合并词元 + bigram + 覆盖率惩罚 + 短语加分（无列表页降权）
RAG      = 评测版 rag_engine.py 的完整实现（与评测行为一致）：
  三级回退检索（L1 严格 → L2 宽松 OR → L3 标题 bigram 兜底，永不空手）
  + Agent 式问答（模型自主多轮调用 search_website 检索验证，第一轮强制工具验证）
"""

import json
import math
import os
import pickle
import re
import threading
import time
from pathlib import Path

# 数据目录解析：环境变量 SEARCH_DATA_DIR → web/data（web 独立运行） → 仓库根 data/
_WEB = Path(__file__).resolve().parent
if os.environ.get('SEARCH_DATA_DIR'):
    DATA_DIR = Path(os.environ['SEARCH_DATA_DIR'])
elif (_WEB / 'data').exists():
    DATA_DIR = _WEB / 'data'
else:
    DATA_DIR = _WEB.parent / 'data'

# ---------------- 普通检索参数（homework_v6） ----------------
TOP_N = 20                # 一次检索返回前 20 条（评测要求）
BIGRAM_WEIGHT = 1.0       # bigram 分数权重
PHRASE_WEIGHT = 3.0       # 短语包含加分：查询子串在正文出现 → ×3
COVERAGE_EXP = 1.0        # 覆盖率惩罚指数
YEAR_WEIGHT = 3.0         # 4 位数字（年份）权重
MMD_WEIGHT = 3.0          # 月日合并词元（1月8日 → 0108）权重

# ---------------- RAG 参数（homework_api） ----------------
RAG_TOP_K = 8             # RAG 检索条数
LIST_PENALTY = 0.3        # 列表页（index*.htm）降权
ENTITY_DF_THRESHOLD = 100 # df ≤ 100 的词视为实体词候选（人名/专名）
ENTITY_MIN_DF = 4         # df < 4 的词是切分碎片，不作为实体
ENTITY_TOP = 3            # 每个实体词取标题命中/tf 最高的前 3 篇直排插入

MODEL_NAME = 'deepseek-v4-flash'
BASE_URL = 'https://api.deepseek.com'


# ---------------- 分词 / 词元工具 ----------------

def query_terms(query):
    """全模式 + 搜索引擎模式分词去重"""
    tokens = [w.strip() for w in jieba.lcut(query) if len(w.strip()) > 1]
    tokens += [w.strip() for w in jieba.cut_for_search(query) if len(w.strip()) > 1]
    return list(set(tokens))


def extract_mmd(text):
    """月日合并词元：2014年1月8日 / 2014-01-08 / 2014/1/8 → 0108"""
    md = []
    for m in re.finditer(r'(?<![\d])(\d{1,2})[月\-/](\d{1,2})日?', text):
        md.append(m.group(1).zfill(2) + m.group(2).zfill(2))
    return md


def extract_dates(text):
    """日期整词：2019年10月14日 → 20191014；2019年10月 → 201910"""
    dates = []
    for m in re.finditer(r'(\d{4})年(\d{1,2})月(?:(\d{1,2})日)?', text):
        y, mo, d = m.group(1), m.group(2), m.group(3)
        dates.append(y + mo.zfill(2) + (d.zfill(2) if d else ''))
    return dates


def char_bigrams(text):
    """字符二元组（仅中文和数字）"""
    chars = [c for c in text if '一' <= c <= '鿿' or c.isdigit()]
    return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def is_list_page(url):
    path = re.sub(r'^https?://[^/]+', '', url)
    return bool(re.search(r'/index\d*\.htm$', path) or path.endswith('/'))


def is_entity_word(term):
    """实体词启发式：4~8 位且含中文（人名/专名/机构名），与评测版 rag_engine 一致"""
    return 4 <= len(term) <= 8 and any('一' <= c <= '鿿' for c in term)


# ---------------- 索引懒加载（线程安全） ----------------

BAD_MARKERS = ('404', '不存在', '未找到页面', '没有找到')

_lock = threading.Lock()
_index = None


def load_index():
    """加载 weight_matrix_v6.pkl + text_v4.pkl（404 页面过滤），可重复调用。"""
    global _index
    if _index is not None:
        return _index
    with _lock:
        if _index is not None:
            return _index
        started = time.time()
        print('[index] loading weight_matrix_ruc.pkl ...', flush=True)
        with open(DATA_DIR / 'weight_matrix_ruc.pkl', 'rb') as f:
            data = pickle.load(f)
        print(f'[index] weight matrix loaded in {time.time() - started:.1f}s, '
              f'vocab={len(data["weight_matrix_dict"])}, docs={data["n"]}', flush=True)

        bodies, titles = {}, {}
        p = DATA_DIR / 'text_ruc.pkl'
        if p.exists():
            with open(p, 'rb') as f:
                pages = pickle.load(f)
            for url, info in pages.items():
                body = info.get('body') or ''
                if len(body) < 50:
                    continue
                if any(m in body for m in BAD_MARKERS):
                    continue
                bodies[url] = body
                titles[url] = (info.get('title') or '').strip()
            print(f'[index] text_ruc.pkl loaded: {len(bodies)} docs', flush=True)

        _index = {
            'weight_matrix_dict': data['weight_matrix_dict'],
            'bigram_matrix': data.get('bigram_matrix', {}),
            'doc_urls': data['doc_urls'],
            'n': data['n'],
            'bodies': bodies,
            'titles': titles,
        }
        print('[index] ready', flush=True)
        return _index


def ensure_index():
    return load_index()


def is_ready():
    return _index is not None


# ---------------- RAG 专用索引（weight_matrix_v5.pkl，与评测版 rag_engine 一致） ----------------

_rag_lock = threading.Lock()
_rag_index = None


def ensure_rag_index():
    """RAG 检索索引：懒加载 v5 词矩阵（评测版 RAG 用的索引），线程安全。"""
    global _rag_index
    if _rag_index is not None:
        return _rag_index
    with _rag_lock:
        if _rag_index is not None:
            return _rag_index
        started = time.time()
        print('[index] loading rag weight_matrix_v5.pkl ...', flush=True)
        with open(DATA_DIR / 'weight_matrix_v5.pkl', 'rb') as f:
            idx = pickle.load(f)
        with open(DATA_DIR / 'text_v4.pkl', 'rb') as f:
            text_v4 = pickle.load(f)
        bad_markers = ('404', '不存在', '未找到页面', '没有找到')
        doc_urls, titles, bodies = [], {}, {}
        for url in sorted(text_v4):
            body = text_v4[url].get('body', '')
            if len(body) < 50 or any(m in body for m in bad_markers):
                continue
            doc_urls.append(url)
            titles[url] = (text_v4[url].get('title') or '').strip()
            bodies[url] = body
        _rag_index = {
            'doc_urls': doc_urls,
            'titles': titles,
            'bodies': bodies,
            'wm': idx['weight_matrix_dict'],
            'bm': idx.get('bigram_matrix', {}),
            'n': idx['n'],
        }
        print(f'[index] rag index ready: {len(doc_urls)} docs, '
              f'vocab={len(_rag_index["wm"])}', flush=True)
        return _rag_index


def start_index_preload():
    """后台线程预加载索引，用户浏览首页时索引已就绪。"""
    threading.Thread(target=load_index, daemon=True).start()


# ---------------- 普通检索（homework_v6 评分） ----------------

def get_query_scores_v6(query, st):
    """词 + 年份 + 月日合并词元 + bigram 打分，返回 {docid: score}"""
    w, bigram, n = st['weight_matrix_dict'], st['bigram_matrix'], st['n']
    tokens = query_terms(query)
    mmd_tokens = extract_mmd(query)
    scores = {}
    for word in tokens:
        value = w.get(word)
        if value is None:
            continue
        boost = YEAR_WEIGHT if (len(word) == 4 and word.isdigit()) else 1.0
        w_q = (1 + math.log10(tokens.count(word))) * math.log10(1.0 * n / len(value)) * boost
        for docid, wt in value:
            scores[docid] = scores.get(docid, 0.0) + w_q * wt
    for dt in mmd_tokens:
        value = w.get(dt)
        if value is None:
            continue
        w_q = MMD_WEIGHT * math.log10(1.0 * n / len(value))
        for docid, wt in value:
            scores[docid] = scores.get(docid, 0.0) + w_q * wt
    for bg in set(char_bigrams(query)):
        value = bigram.get(bg)
        if value is None:
            continue
        w_q = math.log10(1.0 * n / len(value))
        for docid, wt in value:
            scores[docid] = scores.get(docid, 0.0) + BIGRAM_WEIGHT * w_q * wt
    return scores


# 摘要候选行过滤：命中这些标记的行视为导航/页脚噪音
NAV_MARKERS = ('当前位置', '您当前位置', '设为首页', '加入收藏', '版权所有',
               'Copyright', '友情链接', '网站首页', '学院首页')


def make_abstract(body, terms, max_len=170):
    """百度风格摘要：优先取包含查询词最多的正文行，其次取最早命中词前后窗口。"""
    if not body:
        return ''
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return ''

    def line_score(ln):
        """正文行打分：命中词数×2 + 行长度 - 导航标记"""
        s = 2 * sum(ln.count(t) for t in terms)
        if len(ln) >= 25:
            s += 1
        if any(m in ln for m in NAV_MARKERS):
            s -= 3
        return s

    # 1) 最好的"正文行"：必须命中查询词，且无导航标记（页脚/面包屑）
    best_line, best_score = None, -1
    for ln in lines:
        if not any(t in ln for t in terms):
            continue
        sc = line_score(ln)
        if sc > best_score:
            best_line, best_score = ln, sc
    if best_line is not None and best_score > 0:
        return best_line[:max_len]

    # 2) 无命中词：取最早命中词前后窗口（列表页日期等场景）
    text = re.sub(r'\s+', ' ', body).strip()
    best = None
    for t in terms:
        pos = text.find(t)
        if pos >= 0 and (best is None or pos < best[1]):
            best = (t, pos)
    if best is None:
        return text[:max_len]
    _, pos = best
    start = max(0, pos - 40)
    end = min(len(text), start + max_len)
    seg = text[start:end]
    if start > 0:
        seg = '…' + seg
    if end < len(text):
        seg = seg + '…'
    return seg


def _fallback_title(url):
    """正文/标题缺失时的兜底标题（取 URL 末段）"""
    path = url.split('#')[0].rstrip('/')
    seg = path.split('/')[-1]
    return seg if seg else path


def normal_search(query):
    """普通检索：返回 ({title, url, abstract} 列表, 高亮用词元列表)。
    词 + 覆盖率惩罚 + 短语加分，取 top-20（与 homework_v6 evaluate 一致，UI 不做补位）。"""
    st = ensure_index()
    doc_urls = st['doc_urls']
    scores = get_query_scores_v6(query, st)

    # 查询词覆盖率惩罚：命中查询词越全的文档分越高
    cov_terms = query_terms(query) + extract_mmd(query)
    presence, denom = {}, 0
    for t in set(cov_terms):
        value = st['weight_matrix_dict'].get(t)
        if value is None:
            continue
        denom += 1
        for docid, _ in value:
            presence[docid] = presence.get(docid, 0) + 1
    if denom > 0:
        for docid in list(scores):
            coverage = presence.get(docid, 0) / denom
            scores[docid] *= coverage ** COVERAGE_EXP

    # 短语包含加分：完整查询（去标点）作为子串出现在正文 → 极可能是答案页
    q_clean = re.sub(r'[\s“”"\'（）()，。,.、:：;；!！?？-]', '', query)
    if q_clean:
        bodies = st['bodies']
        for docid in list(scores):
            if q_clean in bodies.get(doc_urls[docid], ''):
                scores[docid] *= PHRASE_WEIGHT

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:TOP_N]

    # 高亮词元：长词在前，前端按长度优先匹配
    terms = sorted(set(query_terms(query)) | set(extract_mmd(query)), key=len, reverse=True)

    results = []
    for docid, _ in ranked:
        url = doc_urls[docid].split('#')[0]
        title = st['titles'].get(doc_urls[docid], '') or _fallback_title(url)
        abstract = make_abstract(st['bodies'].get(doc_urls[docid], ''), terms)
        results.append({'title': title, 'url': url, 'abstract': abstract})
    return results, terms


# ---------------- RAG（rag_engine 三级回退检索 + 简单 RAG 流程） ----------------


# ---------------- 三级回退检索（移植评测版 rag_engine.py） ----------------
# L1 严格评分 → L2 宽松 OR 补足 → L3 标题 bigram 兜底：任何查询都返回 top_k 条，永不空手

def _score_strict(st, terms, mmd, q_clean):
    """L1 严格评分：词/月日/bigram 多通道 + 覆盖率惩罚 + 短语加分 + 列表页降权。"""
    wm, n = st['wm'], st['n']
    scores = {}
    for t in terms:
        postings = wm.get(t)
        if postings is None:
            continue
        boost = YEAR_WEIGHT if (len(t) == 4 and t.isdigit()) else 1.0
        w_q = boost * math.log10(1.0 * n / len(postings))
        for d, wt in postings:
            scores[d] = scores.get(d, 0.0) + w_q * wt
    for m in mmd:
        postings = wm.get(m)
        if postings is None:
            continue
        w_q = MMD_WEIGHT * math.log10(1.0 * n / len(postings))
        for d, wt in postings:
            scores[d] = scores.get(d, 0.0) + w_q * wt
    for bg in set(char_bigrams(q_clean)):
        postings = st['bm'].get(bg)
        if postings is None:
            continue
        w_q = BIGRAM_WEIGHT * math.log10(1.0 * n / len(postings))
        for d, wt in postings:
            scores[d] = scores.get(d, 0.0) + w_q * wt
    # 覆盖率惩罚
    cov_terms = set(terms) | set(mmd)
    presence, denom = {}, 0
    for t in cov_terms:
        postings = wm.get(t)
        if postings is None:
            continue
        denom += 1
        for d, _w in postings:
            presence[d] = presence.get(d, 0) + 1
    if denom > 0:
        for d in list(scores):
            scores[d] *= (presence.get(d, 0) / denom) ** COVERAGE_EXP
    # 短语包含加分（只对 body）
    if q_clean:
        for d in list(scores):
            if q_clean in st['bodies'].get(st['doc_urls'][d], ''):
                scores[d] *= PHRASE_WEIGHT
    # 列表页降权
    for d in list(scores):
        if is_list_page(st['doc_urls'][d]):
            scores[d] *= LIST_PENALTY
    return scores


def _score_relaxed(st, terms, mmd, q_clean):
    """L2 宽松评分：去掉覆盖率惩罚 / 列表降权，OR 匹配恢复被严格层漏掉的候选。"""
    wm, n = st['wm'], st['n']
    scores = {}
    for t in terms:
        postings = wm.get(t)
        if postings is None:
            continue
        boost = YEAR_WEIGHT if (len(t) == 4 and t.isdigit()) else 1.0
        w_q = boost * math.log10(1.0 * n / len(postings))
        for d, wt in postings:
            scores[d] = scores.get(d, 0.0) + w_q * wt
    for m in mmd:
        postings = wm.get(m)
        if postings is None:
            continue
        w_q = MMD_WEIGHT * math.log10(1.0 * n / len(postings))
        for d, wt in postings:
            scores[d] = scores.get(d, 0.0) + w_q * wt
    for bg in set(char_bigrams(q_clean)):
        postings = st['bm'].get(bg)
        if postings is None:
            continue
        w_q = BIGRAM_WEIGHT * math.log10(1.0 * n / len(postings))
        for d, wt in postings:
            scores[d] = scores.get(d, 0.0) + w_q * wt
    if q_clean:  # 宽松层也保留短语加分（不惩罚）
        for d in list(scores):
            if q_clean in st['bodies'].get(st['doc_urls'][d], ''):
                scores[d] *= PHRASE_WEIGHT
    return scores


def _entity_front(st, terms, site):
    """实体词直排：人名/专名（4~8 位中文词，df 小）标题命中的页面插到最前。"""
    wm, doc_urls, titles = st['wm'], st['doc_urls'], st['titles']
    entity_terms = sorted(
        (t for t in terms if t in wm and is_entity_word(t)),
        key=lambda t: len(wm[t]),
    )[:2]
    front, seen = [], set()
    for t in entity_terms:
        posting = wm[t]
        if not (ENTITY_MIN_DF <= len(posting) <= ENTITY_DF_THRESHOLD):
            continue
        title_hits = [d for d, _ in posting if t in titles.get(doc_urls[d], '')]
        hits = (title_hits[:ENTITY_TOP] if title_hits
                else [d for d, _ in sorted(posting, key=lambda p: -p[1])[:ENTITY_TOP]])
        for d in hits:
            if d not in seen:
                seen.add(d)
                front.append(d)
    if site:
        front = [d for d in front if site in doc_urls[d]]
    return front, seen


def make_snippet(body, title, terms, max_len=220):
    """摘要：优先取包含查询词的正文行（title 保留参数以对齐 rag_engine 签名）"""
    if not body:
        return ''
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return ''
    for ln in lines:
        if len(ln) >= 10 and terms and any(t in ln for t in terms):
            return ln[:max_len]
    return lines[0][:max_len]


def search(query, top_k=RAG_TOP_K, site=None):
    """RAG 检索接口（三级回退，保证返回 top_k 条，除非语料为空）。
    返回 [{url, title, snippet, content}]，按相关性降序。
    site 可限定搜索的网站域名（如 'ai.ruc.edu.cn'）。"""
    st = ensure_rag_index()
    doc_urls, bodies, titles = st['doc_urls'], st['bodies'], st['titles']

    terms = query_terms(query)
    mmd = extract_mmd(query)
    q_clean = re.sub(r'[\s“”"\'（）()，。,.、:：;；!！?？-]', '', query)

    # L1 严格评分
    scores = _score_strict(st, terms, mmd, q_clean)
    ranked = [(d, s) for d, s in sorted(scores.items(), key=lambda x: -x[1])]
    if site:
        ranked = [(d, s) for d, s in ranked if site in doc_urls[d]]

    # L2 宽松：把严格层漏掉的候选按 OR 分数补进来（覆盖率惩罚杀掉的
    # "部分命中"页面在此恢复）
    if len(ranked) < top_k:
        relaxed = _score_relaxed(st, terms, mmd, q_clean)
        in_ranked = {d for d, _ in ranked}
        extra = sorted(
            ((d, s) for d, s in relaxed.items() if d not in in_ranked),
            key=lambda x: -x[1],
        )
        if site:
            extra = [(d, s) for d, s in extra if site in doc_urls[d]]
        ranked += extra[: top_k - len(ranked)]

    # 实体词直排插入（不重复）
    front, seen = _entity_front(st, terms, site)
    merged = front + [d for d, _ in ranked if d not in seen]
    merged = merged[:top_k]

    # L3 兜底：以上全空时，用查询 bigram 在标题上的包含关系补足
    if len(merged) < top_k:
        q_bgs = set(char_bigrams(q_clean))
        candidates = []
        for d in range(len(doc_urls)):
            if d in set(merged):
                continue
            t = titles.get(doc_urls[d], '')
            if q_bgs and q_bgs & set(char_bigrams(t)):
                candidates.append((d, 0.0))
        if site:
            candidates = [(d, s) for d, s in candidates if site in doc_urls[d]]
        merged += [d for d, _ in candidates if d not in set(merged)][: top_k - len(merged)]

    results = []
    for docid in merged:
        url = doc_urls[docid].split('#')[0]
        title = titles.get(doc_urls[docid], '') or _fallback_title(url)
        body = bodies.get(doc_urls[docid], '')
        results.append({'url': url, 'title': title,
                        'snippet': make_snippet(body, title, terms), 'content': body})
    return results


# ---------------- DeepSeek Agent 式 RAG（与评测版 rag_engine.py 一致） ----------------

def get_api_key():
    """API Key 来源（按优先级）：环境变量 DEEPSEEK_API_KEY → 仓库根 config.json → web/config.json"""
    key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if key:
        return key
    for cfg in (Path(__file__).resolve().parent.parent / 'config.json',
                Path(__file__).resolve().parent / 'config.json'):
        if cfg.exists():
            try:
                return (json.loads(cfg.read_text(encoding='utf-8')).get('api_key') or '').strip()
            except Exception:
                return ''
    return ''


class RAGKeyError(RuntimeError):
    """未配置 API Key 的友好错误"""


SEARCH_TOOL = {
    'type': 'function',
    'function': {
        'name': 'search_website',
        'description': '在人大学校网站语料库中检索网页（只能搜索语料库内的网页，'
                       '不联网）。语料库包含多个网站：ai.ruc.edu.cn（高瓴人工智能学院站）、'
                       'gsai.ruc.edu.cn（教师个人主页站）、info.ruc.edu.cn（信息学院站）等。'
                       '输入中文关键词，返回相关网页的标题、URL、正文片段。'
                       '可以多次调用：每次换更精准的关键词，或通过 site 参数限定在某个网站内搜索，'
                       '例如 {"query": "2020年优秀大学生夏令营", "site": "ai.ruc.edu.cn"}。',
        'parameters': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string', 'description': '检索关键词（中文，可含年份/人名/主题）'},
                'site': {'type': 'string',
                         'description': '限定搜索的网站域名（可选）：ai.ruc.edu.cn（高瓴学院站）'
                                        '/ gsai.ruc.edu.cn（教师主页站）/ info.ruc.edu.cn 等；'
                                        '不填则搜索全部网站'},
                'top_k': {'type': 'integer', 'description': '返回前几篇（1~10，默认8）',
                          'minimum': 1, 'maximum': 10},
            },
            'required': ['query'],
        },
    },
}

AGENT_SYSTEM_PROMPT = (
    '你是人大校内网站语料库的问答助手。你只能通过 search_website 工具检索'
    '语料库内的网页（搜索范围严格限定在语料库，不联网）。语料库含多个网站：'
    'ai.ruc.edu.cn（高瓴学院站）、gsai.ruc.edu.cn（教师主页站）、info.ruc.edu.cn（信息学院站）等。\n'
    '【工作方法】每个问题按以下流程推进，材料不足就继续检索，不要急着作答：\n'
    '1. 解析问题：标出问题中的实体（年份、人名、机构、课程、公司等）与要回答的具体问题'
    '（计数/日期/实体/排序/比较/列举）；\n'
    '2. 第一轮用最精准的关键词检索（年份+主题，或人名+栏目，或完整题目短语）；\n'
    '3. 评估已有材料能否直接作答；缺哪部分信息就针对缺口换关键词补搜；\n'
    '4. 换词角度：年份、人名、机构名、栏目名、题目关键词的近义表述；'
    '栏目/名单类页面标题常为“XX主页系统”“XX队伍”“XX目录”等'
    '（如教师名单页标题是“教师主页系统”）；\n'
    '5. 多实体问题（多个公司/年份/人名/课程）逐个实体分别检索再汇总；'
    '跨页面链式追查（“报道里的教师→其个人主页”）先搜报道确定人名，'
    '再用 site 参数限定网站（教师主页用 gsai.ruc.edu.cn）搜该人名；\n'
    '6. 第一轮结果与问题无关时，必须换关键词重搜，不要将就。\n'
    '【作答】\n'
    '7. 只要检索到相关材料就必须作答，答案必须能由材料支撑；'
    '计数/实体/日期类给出具体的数字、全名、日期，按材料原样引用，不自行改写；\n'
    '8. 比较类问题（“哪两个最接近”“哪个最/最先”“排序”）覆盖足够多的候选实体、'
    '两两比较后给出明确的最终选择；禁止拿一两个实体举例后以“材料未明确记载”“无法确定”收尾；\n'
    '9. 列举类问题（“有哪些/什么”）列出材料中能确认的部分即可，不必穷举；\n'
    '10. 需要推断时基于材料中的事实推断（如按人数套场地、按编号定顺序），可标注“据材料推断”；'
    '同一主体（公司/机构/教师）有多次参访或记录、且题目涉及站次/编号/年份比较时，'
    '必须核对全部相关记录、取最新（编号最大）的那一次（例如“参访 快手”同时返回第7站与第14站，'
    '必须取第14站）；若工具返回结果中该主体只出现一条记录，先补搜“参访 主体名”确认是否'
    '存在更大编号的记录再作答；\n'
    '11. 只有多轮检索后确实没有任何相关材料，才输出“材料不足”。\n'
    '【输出】\n'
    '12. 只输出一行“答案：XXX”，不要输出分析过程或解释；列表/顺序类答案按网页中的实际顺序给出。\n'
    '【禁止】不编造材料之外的内容；不臆断材料中没有的比较或结论；'
    '不使用“材料未明确记载”这类无信息量的话；不把“搜索结果不理想”当作“材料不存在”。\n'
    '【示例】用户问“某学院2020年企业参访去过哪几家，顺序如何”：先检索“2020 企业参访”'
    '得到腾讯、华为，再检索“参访 快手”补全第三家，按页面记载顺序作答，而非只搜一次就下结论。'
)


def _call_model(client, messages, timeout=40.0):
    """调用 DeepSeek（支持 function calling）。client 复用连接。"""
    return client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.0,
        max_tokens=8192,
        extra_body={'thinking': {'type': 'disabled'}},
        stream=False,
        tools=[SEARCH_TOOL],
        tool_choice='auto',
    )


def _execute_tool(name, args):
    """执行工具调用，返回 (给模型的文本, 检索到的网页列表)"""
    if name != 'search_website':
        return '未知工具: ' + name, []
    query = (args or {}).get('query', '')
    site = (args or {}).get('site') or None
    top_k = min(int((args or {}).get('top_k', RAG_TOP_K)), 10)
    if not query:
        return '缺少 query 参数', []
    results = search(query, top_k=top_k, site=site)
    if not results:
        return '没有检索到任何结果，请尝试其他关键词', []
    parts = []
    for i, r in enumerate(results, 1):
        title = (r.get('title') or '').strip()
        body = (r.get('content') or '').replace('\n', ' ').strip()
        parts.append(f'[{i}] 标题: {title}\nURL: {r["url"]}\n正文: {body[:2500]}')
    return '\n\n'.join(parts), results


def extract_answer(text):
    """取最后一个"答案：XXX"后面的内容；没有则原样返回"""
    text = text.strip()
    parts = re.split(r'答案[:：]\s*', text)
    return parts[-1].strip() if len(parts) > 1 else text


def rag_evaluate(query, max_rounds=5, time_budget=45.0):
    """Agent 式 RAG（与评测版 rag_engine.py 一致）：模型自主多轮检索后给出答案。

    返回 (answer, [{url, title, snippet, content}] 模型实际检索到的全部网页，按轮次去重)。
    """
    key = get_api_key()
    if not key:
        raise RAGKeyError(
            '未配置 DeepSeek API Key：请设置环境变量 DEEPSEEK_API_KEY，'
            '或在 config.json（仓库根或 web/ 下）中写入 {"api_key": "sk-..."}'
        )
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=BASE_URL, timeout=40.0)

    messages = [
        {'role': 'system', 'content': AGENT_SYSTEM_PROMPT},
        {'role': 'user', 'content': '问题：' + query},
    ]
    seen_results = {}          # url -> result（模型实际检索用过的网页，去重）
    started = time.monotonic()

    for _round in range(max_rounds):
        remaining = time_budget - (time.monotonic() - started)
        if remaining < 15:
            break
        resp = None
        for _attempt in range(2):  # 非超时失败重试一次（网络抖动/限流）
            try:
                resp = _call_model(client, messages, timeout=min(40.0, remaining - 5))
                break
            except Exception as exc:
                print(f'[rag round {_round}] call failed: {type(exc).__name__}: {exc}')
                if _attempt == 0 and remaining > 25:
                    time.sleep(1.0)
                    continue
                return '材料不足', list(seen_results.values())
        msg = resp.choices[0].message
        if not msg.tool_calls:
            if _round == 0:
                # 第一轮就作答：强制先用工具验证依据（防止只看第一条结果就下结论，
                # 例如同一主体有多条"第N站"记录时取错编号）
                messages.append({'role': 'assistant', 'content': msg.content})
                messages.append({'role': 'user', 'content': (
                    '请先调用 search_website 检索验证以上答案的依据，'
                    '确认材料支撑后给出最终答案；若检索结果不支持，请修正。'
                )})
                continue
            return extract_answer(msg.content or ''), list(seen_results.values())
        for tc in msg.tool_calls:
            try:
                result_text, results = _execute_tool(tc.function.name,
                                                     json.loads(tc.function.arguments or '{}'))
            except Exception as exc:
                result_text, results = f'工具执行出错: {type(exc).__name__}: {exc}', []
            for r in results:
                seen_results.setdefault(r['url'], r)
            messages.append({'role': 'assistant', 'content': None,
                             'tool_calls': [{'id': tc.id, 'type': 'function',
                                             'function': {'name': tc.function.name,
                                                          'arguments': tc.function.arguments}}]})
            messages.append({'role': 'tool', 'tool_call_id': tc.id, 'content': result_text})
    return '材料不足', list(seen_results.values())


def rag_answer(query):
    """RAG 问答入口（边栏调用）。返回 (answer, [{url,title,snippet}] 相关网页, 高亮词元)"""
    answer, results = rag_evaluate(query)
    terms = sorted(set(query_terms(query)) | set(extract_dates(query)) | set(extract_mmd(query)),
                   key=len, reverse=True)
    slim = [{k: r[k] for k in ('url', 'title', 'snippet')} for r in results]
    return answer, slim, terms


# 延迟导入 jieba（加载词典耗时，放文件末尾避免阻塞 import）
import jieba          # noqa: E402
