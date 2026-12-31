@echo off
chcp 65001 >nul
cd /d %~dp0
if not exist model.pkl (
  echo 未找到模型文件，正在自动训练...
  python train_model.py
)
echo 正在启动校园运动数据分析与预测系统...
python backend\app.py
pause
