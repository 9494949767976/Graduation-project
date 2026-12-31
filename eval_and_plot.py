import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

bundle = joblib.load("model.pkl")
models = bundle["models"]
metrics = pd.DataFrame(bundle["metrics"])
df = pd.read_csv("cleaned_data.csv")

# 1. 多模型对比柱状图（按任务选 R2）
pivot_r2 = metrics.pivot(index="任务", columns="模型", values="测试集R2")
pivot_r2.plot(kind="bar", figsize=(9, 5), width=0.75)
plt.title("多任务多模型测试集 R² 对比")
plt.ylabel("R2")
plt.xticks(rotation=0)
plt.ylim(-0.1, 1.05)
plt.tight_layout()
plt.savefig("model_r2_compare.png", dpi=150)
plt.close()
print("已保存：model_r2_compare.png")

pivot_mae = metrics.pivot(index="任务", columns="模型", values="测试集MAE")
pivot_mae.plot(kind="bar", figsize=(9, 5), width=0.75)
plt.title("多任务多模型测试集 MAE 对比")
plt.ylabel("MAE（秒或BMI单位）")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_mae_compare.png", dpi=150)
plt.close()
print("已保存：model_mae_compare.png")

# 2. 男生1000米真实值 vs 预测值图
item = models["male_1000m"]
sub = df[(df["性别"] == 1) & (df["耐力跑秒"].between(170, 360))].dropna(subset=["耐力跑秒"]).copy()
X = sub[item["features"]].astype(float)
y = sub["耐力跑秒"].astype(float)

_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pred_model = item["model"].predict(X_test)

if item.get("standardize_groups"):
    # 注意：这里简单用全局反标准化做可视化；后台接口是按男女+年级精确反变换
    pred = pred_model * item["global_std"] + item["global_mean"]
else:
    pred = pred_model

plt.figure(figsize=(7, 5))
plt.scatter(y_test, pred, alpha=0.55, color="#2563eb")
vmin, vmax = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
plt.plot([vmin, vmax], [vmin, vmax], "r--", label="理想线 y=x")
plt.xlabel("真实1000米（秒）")
plt.ylabel("预测1000米（秒）")
plt.title(f"男生1000米预测：真实值 vs 预测值（{item['best_model_name']}）")
plt.legend()
plt.tight_layout()
plt.savefig("predict_vs_true_1000m.png", dpi=150)
plt.close()
print("已保存：predict_vs_true_1000m.png")

# 3. 特征重要性图
importance = pd.DataFrame(bundle["importance"]).sort_values("value", ascending=True)
plt.figure(figsize=(8, 5))
plt.barh(importance["name"], importance["value"], color="#10b981")
plt.title("特征重要性（男生1000米参考）")
plt.xlabel("重要性")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("已保存：feature_importance.png")

# 4. 各年级平均耐力跑趋势
trend = df.groupby(["测试年级", "性别"])["耐力跑秒"].mean().unstack()
trend.columns = ["男生1000米", "女生800米"] if len(trend.columns) == 2 else trend.columns
trend.plot(figsize=(8, 5), marker="o")
plt.title("各年级平均耐力跑成绩趋势")
plt.xlabel("测试年级")
plt.ylabel("平均秒数")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grade_endurance_trend.png", dpi=150)
plt.close()
print("已保存：grade_endurance_trend.png")

# 5. 导出模型对比表
metrics.to_csv("model_compare_final.csv", index=False, encoding="utf-8-sig")
print("已保存：model_compare_final.csv")
print("\n模型对比表：")
print(metrics.to_string(index=False))