# 限定网站范围内的多策略搜索引擎

[中文](README.zh-CN.md) | [English](README.md)

针对校内限定网站集合的搜索引擎，课程项目完整源码：**并发爬虫 → 倒排索引 → TF-IDF 权重矩阵 → 多通道检索评分**，
并附一套 **Agent 式检索增强生成（RAG）智能问答系统**。

当前语料为中国人民大学各学院网站（`ruc`），数据文件按语料命名：`text_ruc.pkl` / `weight_matrix_ruc.pkl`。
支持通过配置种子站点轻松接入新的网站集合（见[添加新语料库](#添加新语料库)）。

## 功能特性

- **并发 BFS 爬虫**：8 线程抓取、超时重试、JS 跳转兜底、404 错误页内容过滤；
- **v6 多策略评分**：词倒排（标题 ×3 / 年份 ×3 / 月日合并词元 ×3）+ 字符 bigram 索引兜底
  + 查询词覆盖率惩罚 + 短语包含加分，在课程验证集 20 题上 **MRR@20 = 1.0000**；
- **Web 界面**：仿百度风格，关键词多色高亮，普通搜索 / RAG 问答一键切换，支持局域网访问；
- **Agent 式 RAG**：DeepSeek 模型自主多轮调用检索工具（`search_website`）验证答案，
  检索端采用三级回退（严格 → 宽松 OR → 标题 bigram），保证任何查询都有材料；
- **语料可插拔**：数据文件与代码分离，换语料只需改种子站点配置 + 重新构建。

## 系统架构

```
┌────────── 离线构建（processing/）──────────┐   ┌────── 在线检索（web/）──────┐
│                                            │   │                             │
│  crawl.py ──► text_ruc.pkl                │   │  main.py  (Flask + waitress) │
│  (BFS 爬虫)    {url: {title, body, anchor}}│   │     │                       │
│        │                                   │   │     ▼                       │
│  backfill.py（可选：仅 URL 列表时回填）     │   │ search_engine.py            │
│        │                                   │   │  ├─ 普通检索 evaluate()     │
│  build_index.py ──► weight_matrix_ruc.pkl │   │  └─ Agent RAG rag_evaluate() │
│  (词倒排+bigram+权重矩阵)   14,874 文档    │   │                             │
│                                            │   │  config.json ──► DeepSeek   │
└────────────────────────────────────────────┘   └─────────────────────────────┘
```

## 目录结构

```
├── processing/            # 离线构建流水线（v6 处理源码）
│   ├── crawl.py           #   并发 BFS 爬虫（种子站点从 config.json 读取）
│   ├── backfill.py        #   回填工具：仅 URL 列表 → 正文语料
│   ├── build_index.py     #   词倒排 + bigram + TF-IDF 权重矩阵 → weight_matrix_ruc.pkl
│   └── evaluate.py        #   检索评测：多通道打分，返回 top-20 URL
├── web/                   # 独立可运行的 Web UI（普通搜索 + RAG）
│   ├── main.py            #   Flask 入口 + waitress 常驻
│   ├── search_engine.py   #   索引懒加载 / 普通检索 / Agent RAG
│   ├── start.bat          #   Windows 一键启动
│   └── templates/ static/ #   前端页面与样式
├── scripts/
│   └── download_data.py   # 从 GitHub Releases 一键下载语料数据
├── docs/                  # 课程报告（已脱敏）
├── data/                  # 数据目录（gitignore，Releases 分发）
└── config.example.json    # 配置模板：api_key + seeds，复制为 config.json 使用
```

## 快速开始（直接跑 Web）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载语料数据（text_ruc.pkl + weight_matrix_ruc.pkl，共约 260MB）
python scripts/download_data.py

# 3. 配置 DeepSeek API Key（仅 RAG 问答模式需要）
#    复制 config.example.json 为 config.json，填入你的 key

# 4. 启动 Web（Windows 也可双击 web/start.bat）
cd web && python main.py
# 浏览器打开 http://localhost:12345/
```

> 数据文件来自 GitHub Releases 附件；也可自己运行 processing/ 流水线从零构建（见下）。

## 从零构建语料与索引

```bash
# ① 爬取网页 → data/all_urls.json + data/text_ruc.pkl（约 1.6 万页面，耗时较长）
python processing/crawl.py

# ② 建索引 → data/weight_matrix_ruc.pkl（约 2 分钟）
python processing/build_index.py

# ③ 评测检索（内置自测查询，也可传任意查询词）
python processing/evaluate.py "2014年1月8日团体赛"
```

## 添加新语料库

1. 在 `config.json` 的 `seeds` 字段填入新站点的种子 URL；
2. 运行 `crawl.py` / `build_index.py`，数据文件命名为 `text_<语料名>.pkl` / `weight_matrix_<语料名>.pkl`；
3. 将 web/search_engine.py 中 `DATA_DIR` 指向新数据文件，或设置环境变量 `SEARCH_DATA_DIR`；
4. web 检索代码无需任何改动。

## API

| 端点 | 说明 |
|---|---|
| `GET /api/search?q=关键词&mode=normal` | 普通检索，返回前 20 条 `{results:[{title,url,abstract}], terms}` |
| `GET /api/search?q=问题&mode=rag` | RAG 问答，返回 `{answer, results:[{url,title,snippet}], terms}` |
| `GET /api/status` | `{index_ready, port, lan_ips}` 索引状态与局域网访问地址 |

## 版本演进（课程迭代记录）

评分机制经验证集驱动的五轮迭代 + 评测服务器实测修订：

| 版本 | 关键改动 | 结果 |
|---|---|---|
| v1 | 基线：纯 TF-IDF | 验证集 MRR 0.6333 |
| v2 | 标题加权 ×3 | 显著提升 |
| v3/v4 | 加列表页降权 + 链接文字降权 ×0.2 | 服务器实测**有害**（TA 答案可能依赖链接文字） |
| v5 | RAG 版本（实体词直排插入修复 TF 陷阱） | 评测用 |
| **v6** | **移除有害机制**，保留标题×3 / 年份×3 / 月日合并词元×3 / bigram / 短语加分 / 覆盖率惩罚 | 验证集 MRR **1.0000**，服务器 TA 答案集 **0.86** |

### 关键机制

- **页面三部分结构化提取**：标题、正文（剔除链接文字）、链接文字分别统计加权，
  链接文字不再污染正文相似度；
- **查询词覆盖率惩罚**：查询的每个词元都应出现在文档中，命中覆盖率低则降权，
  避免"命中一个常见词"的垃圾文档排前；
- **日期格式兼容**：`1月8日` / `01-08` / `1/8` 统一为合并词元 `0108` 参与倒排；
- **bigram 字符索引**：中文分词未登录词/拼写碎片时的兜底召回；
- **实体词直排插入（RAG）**：低文档频率（4 ≤ df ≤ 100）的人名/专名词，
  将其标题命中或 tf 最高的前 3 篇直排到结果前列，修复"教师主页被新闻页压过"的 TF 陷阱。

## 免责声明

- 语料为公开可访问的校园网站内容，仅用于课程学习与检索研究；
- 报告见 [docs/report.pdf](docs/report.pdf)（已移除个人信息）。
