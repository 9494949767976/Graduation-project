校园运动数据分析与预测系统



一、项目简介



本项目基于中学生体质健康测试数据，实现一个集数据清洗、可视化分析、机器学习预测和后台管理于一体的 Web 系统。主要解决校园运动数据分散、利用率低、缺少趋势预测等问题。



系统采用 Flask 提供后端接口，Vue 3 与 Element Plus 构建前端页面，使用 SQLite 存储数据，通过 Pandas、Scikit-learn 和 XGBoost 完成数据处理与模型训练。

系统截图

系统总览：(docs/screenshots/overview.png)

个人运动报告：(docs/screenshots/profile.png)

运动趋势预测：(docs/screenshots/predict.png)



二、主要功能



1\. 数据管理

支持 Excel 数据导入、分页查询、按编号或地区搜索、按性别筛选、新增记录和删除记录。



2\. 可视化分析

展示男女生 BMI 分布、各年级 50 米跑平均成绩、身高与肺活量相关性、耐力跑与引体向上/仰卧个数关系，以及特征重要性和多模型性能对比。



3\. 多指标预测

支持男生 1000 米、女生 800 米、50 米跑和 BMI 预测。系统自动对比线性回归、随机森林和 XGBoost，按交叉验证结果选择较优模型，并输出等级与运动建议。



4\. 个人运动报告

输入学生编号可生成个人报告，包括能力雷达图、同群体对比、历次成绩趋势和个性化运动建议，并可将该生数据一键带入预测页面。



5\. 用户与权限管理

内置管理员、体育教师、学生三种角色，不同角色显示不同菜单。演示账号密码均为 123456：

管理员 admin

体育教师 teacher

学生 student



三、技术栈



1\. 后端：Python、Flask、SQLite、Pandas、Joblib

2\. 前端：Vue 3、Element Plus、ECharts（CDN 引入，无需 Node 编译）

3\. 机器学习：Scikit-learn、XGBoost、随机森林、线性回归

4\. 数据处理：缺失值中位数填充、异常值过滤、按性别与年级标准化耐力跑成绩



&#x20;四、项目结构



```text

├── train\_model.py              训练模型并生成数据库

├── backend/app.py              Flask 后端接口

├── frontend/index.html         Vue 前端页面

├── model\_compare\_final.csv     多模型对比结果

├── cleaned\_male\_1000m.csv      清洗后的男生样本数据

├── system\_test\_results.csv     系统接口测试结果

├── start\_all.bat               一键启动脚本

├── README.md                   项目说明

└── \*.png                       模型与特征分析图表

