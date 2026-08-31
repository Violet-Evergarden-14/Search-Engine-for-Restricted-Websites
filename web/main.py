# -*- coding: utf-8 -*-
"""Web UI 入口：常驻后端服务（waitress 生产级 WSGI 服务器）。

- GET /            ：搜索页面（普通搜索 / RAG 问答 两种模式，可随时切换）
- GET /api/search  ：JSON API（q=查询词&mode=normal|rag），前端 fetch 渲染
- GET /api/status  ：索引加载状态 + 本机/局域网访问地址

启动：双击 start.bat，或 cd webui && python main.py
启动后控制台会打印本机与局域网访问地址，同一网络下的手机/电脑也能访问。
"""

import logging
import os
import socket
import threading
import time

from flask import Flask, jsonify, render_template, request

import search_engine as se

# 日志：waitress 访问日志输出到控制台/日志文件（INFO 级别）
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')

app = Flask(__name__)

# 后台预加载索引（187MB pickle，加载约需几十秒）
threading.Thread(target=se.load_index, daemon=True).start()


def get_lan_ips():
    """获取本机局域网 IP 列表（提示手机/其他设备如何访问）"""
    ips = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip.startswith('127.') or ip in ips:
                continue
            ips.append(ip)
    except Exception:
        pass
    return ips


def print_access_urls(port):
    """启动横幅：打印本机与局域网访问地址"""
    print()
    print('=' * 60)
    print('  人大智搜 Web UI 已启动')
    print('  本机访问:    http://localhost:%d/' % port)
    for ip in get_lan_ips():
        print('  局域网访问:  http://%s:%d/   (同一网络下的手机/电脑可打开)' % (ip, port))
    print('  关闭本窗口(或 Ctrl+C)即停止服务')
    print('=' * 60, flush=True)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    return jsonify({
        'index_ready': se.is_ready(),
        'port': int(os.environ.get('PORT', '12345')),
        'lan_ips': get_lan_ips(),
    })


@app.route('/api/search')
def api_search():
    q = (request.args.get('q') or '').strip()
    mode = (request.args.get('mode') or 'normal').strip()
    if not q:
        return jsonify({'ok': False, 'error': '请输入查询词'}), 400
    logging.info('search mode=%s q=%s', mode, q[:60])
    started = time.perf_counter()

    try:
        if mode == 'rag':
            answer, results, terms = se.rag_answer(q)
            data = {'ok': True, 'mode': 'rag', 'answer': answer,
                    'results': results, 'terms': terms}
        else:
            results, terms = se.normal_search(q)
            data = {'ok': True, 'mode': 'normal',
                    'results': results, 'terms': terms}
        data['elapsed_ms'] = int((time.perf_counter() - started) * 1000)
        logging.info('search done mode=%s elapsed=%dms results=%d',
                     mode, data['elapsed_ms'], len(results))
        return jsonify(data)
    except se.RAGKeyError as exc:
        logging.warning('search failed mode=%s: %s', mode, exc)
        return jsonify({'ok': False, 'error': str(exc), 'mode': mode})
    except Exception as exc:
        logging.exception('search error mode=%s q=%s', mode, q[:60])
        return jsonify({'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'mode': mode}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', '12345'))
    print_access_urls(port)
    # 生产级 WSGI 服务器：长驻后台，多线程并发（RAG 调用可能耗时较长）
    from waitress import serve
    serve(app, host='0.0.0.0', port=port, threads=16)
