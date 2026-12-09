@echo off
rem 无人值守启动器：切到工作区，用绝对路径调 python 跑 run_all.py
cd /d "C:\Users\34318\Desktop\embedding is all you need"
set PY="C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
%PY% "10.16\spec\run_all.py" >> "10.16\spec\logs\run_all_stdout.log" 2>&1
