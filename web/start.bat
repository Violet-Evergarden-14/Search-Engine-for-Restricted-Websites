@echo off
chcp 65001 >nul
title 人大智搜 Web UI 后端
cd /d %~dp0

rem 优先使用项目虚拟环境，否则用系统 python
set PY=python
if exist ..\.venv\Scripts\python.exe set PY=..\.venv\Scripts\python.exe

echo ============================================================
echo   人大智搜 Web UI 后端启动中...
echo   启动后请保持本窗口开着（关闭本窗口即停止服务）
echo   服务异常退出会自动重启
echo ============================================================
echo.

:loop
%PY% main.py
echo.
echo [%date% %time%] 服务已退出，5 秒后自动重启（按 Ctrl+C 可取消）...
timeout /t 5 /nobreak >nul
goto loop
