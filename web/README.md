# Web UI（独立可运行）

基于自建倒排索引（weight_matrix_ruc.pkl）+ DeepSeek 大模型（简单 RAG）的搜索引擎 Web 界面，
仿百度风格：标题/摘要关键词多色高亮，普通搜索与 RAG 问答两种模式一键切换。

本目录可以单独拷贝出去运行（连同 `data/` 目录和 Python 环境），也可以放在仓库根目录下运行
（此时数据文件从仓库根的 `data/` 读取）。

## 目录结构

```
web/
├── main.py            # Flask 入口 + waitress 常驻服务（/、/api/search、/api/status）
├── search_engine.py   # 后端：索引懒加载、普通检索、摘要、Agent 式 RAG
├── start.bat          # Windows 一键启动（保持窗口开着即服务在线，异常自动重启）
├── templates/index.html
├── static/app.js      # 模式切换 + 关键词多色高亮 + 结果渲染 + 页脚访问地址
├── static/style.css
├── config.example.json # 复制为 config.json，填入 {"api_key": "sk-..."}，RAG 模式需要
├── requirements.txt
└── data/              # 数据目录：放 text_ruc.pkl + weight_matrix_ruc.pkl
```

数据文件（text_ruc.pkl / weight_matrix_ruc.pkl）下载方式见仓库根 README，
或用根目录 `scripts/download_data.py` 一键下载。也可以通过 `SEARCH_DATA_DIR` 环境变量指向任意数据目录。

## 启动（任选其一）

**方式一：双击 [start.bat](start.bat)**（推荐，Windows）
保持弹出的黑色窗口开着 = 服务在线；关闭窗口 = 停止；进程崩溃会自动重启。

**方式二：命令行**
```bash
pip install -r requirements.txt   # 首次
python main.py
```

启动后控制台会显示类似：

```
============================================================
  人大智搜 Web UI 已启动
  本机访问:    http://localhost:12345/
  局域网访问:  http://172.16.93.112:12345/   (同一网络下的手机/电脑可打开)
  关闭本窗口(或 Ctrl+C)即停止服务
============================================================
```

浏览器打开 http://localhost:12345/ 即可使用（首页页脚也会显示访问地址）。

## 使用

- **普通搜索**：输入查询词返回前 20 条相关网页，标题与摘要中命中的关键词按词元多色高亮；
- **RAG 问答**：点右侧边栏唤起，先检索 top-8 网页（三级回退检索：L1 严格评分 → L2 宽松 OR 补足 →
  L3 标题 bigram 兜底，保证任何查询都有材料），整合后交给 DeepSeek（deepseek-v4-flash）Agent 式总结
  （模型可自主多轮调用检索工具），返回答案 + 相关网页列表。

## 常见问题

- **端口被占用**：`netstat -ano | findstr :12345` 找到 PID 后 `taskkill /F /PID <PID>`，再重新启动。
- **RAG 报"未配置 API Key"**：把 key 写入 config.json（复制 config.example.json 改名），
  或设置环境变量 `DEEPSEEK_API_KEY`。key 存放在仓库根 config.json 或本目录 config.json 均可。
- **换端口**：`set PORT=8080` 后启动，访问 http://localhost:8080/ 。

## API

| 端点 | 说明 |
|---|---|
| `GET /api/search?q=关键词&mode=normal` | 普通检索，返回 `{results:[{title,url,abstract}], terms}` |
| `GET /api/search?q=问题&mode=rag` | RAG，返回 `{answer, results:[{url,title,snippet}], terms}` |
| `GET /api/status` | `{index_ready, port, lan_ips}` 状态与访问地址 |

启动时后台预加载索引（约 187MB，加载约几十秒），未就绪时搜索请求会自动等待。
