# Multi-Strategy Search Engine for Restricted Websites

[English](README.md) | [中文](README.zh-CN.md)

A search engine for a restricted set of campus websites — complete course-project source code:
**concurrent crawler → inverted index → TF-IDF weight matrix → multi-channel retrieval scoring**,
plus an **agentic Retrieval-Augmented Generation (RAG) Q&A system**.

The current corpus is the website collection of Renmin University of China (RUC) schools (named `ruc`).
Data files follow the corpus naming convention: `text_ruc.pkl` / `weight_matrix_ruc.pkl`.
New website collections can be plugged in by changing the seed-site configuration
(see [Adding a New Corpus](#adding-a-new-corpus)).

## Features

- **Concurrent BFS crawler**: 8-thread fetching, timeout retry, JS-redirect fallback,
  content-based 404 page filtering;
- **v6 multi-strategy scoring**: word inverted index (title ×3 / year ×3 / month-day merged token ×3)
  + character bigram index fallback + query-coverage penalty + phrase-boost,
  achieving **MRR@20 = 1.0000** on the 20-question course validation set;
- **Web UI**: Baidu-style interface with multi-color keyword highlighting,
  one-click toggle between normal search and RAG Q&A, LAN access supported;
- **Agentic RAG**: DeepSeek model autonomously calls the `search_website` tool over multiple rounds
  to verify answers; the retrieval side uses three-level fallback
  (strict → loose OR → title bigram) so no query ever returns empty;
- **Pluggable corpora**: data files are decoupled from code — switch corpus by changing
  seed sites in the config and rebuilding.

## Architecture

```
┌──── Offline build (processing/) ────┐   ┌──── Online retrieval (web/) ────┐
│                                     │   │                                │
│  crawl.py ──► text_ruc.pkl         │   │  main.py  (Flask + waitress)    │
│  (BFS crawler)  {url: {title,      │   │     │                          │
│                  body, anchor}}    │   │     ▼                          │
│        │                           │   │ search_engine.py               │
│  backfill.py (optional: backfill   │   │  ├─ normal search evaluate()   │
│   bodies from a URL list)          │   │  └─ agentic RAG rag_evaluate() │
│        │                           │   │                                │
│  build_index.py ──► weight_matrix_ │   │  config.json ──► DeepSeek API  │
│  (word + bigram + TF-IDF) ruc.pkl  │   │                                │
│                       14,874 docs  │   │                                │
└─────────────────────────────────────┘   └────────────────────────────────┘
```

## Directory Layout

```
├── processing/            # Offline build pipeline (v6 processing source)
│   ├── crawl.py           #   Concurrent BFS crawler (seeds from config.json)
│   ├── backfill.py        #   Backfill tool: URL list → body corpus
│   ├── build_index.py     #   Word inverted + bigram + TF-IDF → weight_matrix_ruc.pkl
│   └── evaluate.py        #   Retrieval evaluation: multi-channel scoring, top-20 URLs
├── web/                   # Standalone runnable Web UI (search + RAG)
│   ├── main.py            #   Flask entry + waitress daemon
│   ├── search_engine.py   #   Lazy index load / normal search / agentic RAG
│   ├── start.bat          #   One-click start on Windows
│   └── templates/ static/ #   Frontend pages and styles
├── scripts/
│   └── download_data.py   # One-click download of corpus data from GitHub Releases
├── docs/                  # Course report (personal info removed)
├── data/                  # Data directory (gitignored, distributed via Releases)
└── config.example.json    # Config template: api_key + seeds → copy to config.json
```

## Quick Start (run the Web directly)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download corpus data (text_ruc.pkl + weight_matrix_ruc.pkl, ~260 MB total)
python scripts/download_data.py

# 3. Configure your DeepSeek API Key (only needed for RAG Q&A mode)
#    Copy config.example.json to config.json and fill in your key

# 4. Start the Web (on Windows you can also double-click web/start.bat)
cd web && python main.py
# Open http://localhost:12345/ in your browser
```

> Data files come from GitHub Releases; alternatively run the processing/ pipeline
> yourself to build everything from scratch (see below).

## Building from Scratch

```bash
# ① Crawl pages → data/all_urls.json + data/text_ruc.pkl (~16k pages, takes a while)
python processing/crawl.py

# ② Build the index → data/weight_matrix_ruc.pkl (~2 minutes)
python processing/build_index.py

# ③ Evaluate retrieval (built-in self-test queries; pass any query as an argument)
python processing/evaluate.py "2014年1月8日团体赛"
```

## Adding a New Corpus

1. Put the new sites' seed URLs in the `seeds` field of `config.json`;
2. Run `crawl.py` / `build_index.py`; name the data files
   `text_<corpus>.pkl` / `weight_matrix_<corpus>.pkl`;
3. Point `DATA_DIR` in web/search_engine.py at the new files, or set the
   `SEARCH_DATA_DIR` environment variable;
4. No changes are needed in the web retrieval code.

## API

| Endpoint | Description |
|---|---|
| `GET /api/search?q=keyword&mode=normal` | Normal search, top-20 `{results:[{title,url,abstract}], terms}` |
| `GET /api/search?q=question&mode=rag` | RAG Q&A, returns `{answer, results:[{url,title,snippet}], terms}` |
| `GET /api/status` | `{index_ready, port, lan_ips}` index status and LAN access URLs |

## Version History (course iterations)

Scoring mechanisms evolved through five validation-set-driven iterations plus
server-side testing:

| Version | Key change | Result |
|---|---|---|
| v1 | Baseline: plain TF-IDF | validation MRR 0.6333 |
| v2 | Title weighting ×3 | significant improvement |
| v3/v4 | Added list-page penalty + anchor-text weighting ×0.2 | **harmful** on server tests (TA answers may rely on anchor text) |
| v5 | RAG version (entity-direct-insertion fixes TF trap) | used for evaluation |
| **v6** | **Removed harmful mechanisms**, kept title×3 / year×3 / month-day token×3 / bigram / phrase boost / coverage penalty | validation MRR **1.0000**, server TA answer set **0.86** |

### Key Mechanisms

- **Three-part structured page extraction**: title, body (anchor text stripped), and anchor
  text are counted with separate weights, so anchor text no longer pollutes body similarity;
- **Query-coverage penalty**: every query token should appear in the document; low coverage is
  down-weighted to prevent garbage documents that hit only one common word from ranking high;
- **Date-format compatibility**: `1月8日` / `01-08` / `1/8` are unified into the merged token
  `0108` for the inverted index;
- **Character bigram index**: fallback recall for out-of-vocabulary words / tokenization fragments;
- **Entity direct insertion (RAG)**: for person/entity names with low document frequency
  (4 ≤ df ≤ 100), their title-hit or top-tf pages are inserted directly at the top of results,
  fixing the TF trap where teacher homepages are outranked by news pages.

## Disclaimer

- The corpus consists of publicly accessible campus website content, used only for
  course learning and retrieval research;
- Report: [docs/report.pdf](docs/report.pdf) (personal information removed).
