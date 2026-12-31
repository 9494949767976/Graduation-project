@echo off
chcp 65001 >nul
cd /d %~dp0
...
if not exist model.pkl (
  echo 未找到 model.pkl，正在重新训练模型...
  python train_model.py
)
echo 正在启动校园运动数据分析与预测系统...
python backend\app.py
pause