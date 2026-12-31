import os
import re
import sqlite3
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

file_candidates = [
    "11.xlsx",
    "11(1).xlsx",
    "data/cleaned_data.csv",
    "cleaned_data.csv"
]
file_path = next((f for f in file_candidates if os.path.exists(f)), None)
if file_path is None:
    raise FileNotFoundError("未找到 11.xlsx 或 cleaned_data.csv")

print("读取文件：", file_path)
if file_path.lower().endswith(".csv"):
    df = pd.read_csv(file_path, encoding="utf-8-sig")
else:
    df = pd.read_excel(file_path)
print("原始数据形状：", df.shape)

def parse_time(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    m = re.search(r"(\d+)\s*['’′]\s*(\d+(?:\.\d+)?)", s)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    try:
        return float(s)
    except Exception:
        return np.nan

existing_endurance = (
    pd.to_numeric(df["耐力跑秒"], errors="coerce")
    if "耐力跑秒" in df.columns
    else pd.Series(np.nan, index=df.index)
)

df["耐力跑秒"] = np.nan
if "长跑秒数（s）" in df.columns:
    df["耐力跑秒"] = pd.to_numeric(df["长跑秒数（s）"], errors="coerce")
if "1000/800M跑" in df.columns:
    df["耐力跑秒"] = df["耐力跑秒"].fillna(df["1000/800M跑"].apply(parse_time))
df["耐力跑秒"] = df["耐力跑秒"].fillna(existing_endurance)
if "长跑秒数（s）" in df.columns:
    df["耐力跑秒"] = pd.to_numeric(df["长跑秒数（s）"], errors="coerce")
if "1000/800M跑" in df.columns:
    df["耐力跑秒"] = df["耐力跑秒"].fillna(df["1000/800M跑"].apply(parse_time))
df["耐力跑秒"] = df["耐力跑秒"].fillna(existing_endurance)
df["性别"] = pd.to_numeric(df["性别"], errors="coerce")

if "测试年级" in df.columns:
    df["测试年级"] = pd.to_numeric(df["测试年级"], errors="coerce").fillna(41)
else:
    df["测试年级"] = 41

if "年" in df.columns:
    df["年"] = pd.to_numeric(df["年"], errors="coerce").fillna(2024)
else:
    df["年"] = 2024

if "出生日期" in df.columns and "年" in df.columns:
    birth_year = df["出生日期"].astype(str).str.extract(r"(\d{4})")[0]
    birth_year = pd.to_numeric(birth_year, errors="coerce")
    df["年龄"] = df["年"] - birth_year
else:
    df["年龄"] = 16

base_features = [
    "身高cm", "体重kg", "BMI", "肺活量ml",
    "50M跑（s）", "立定跳远cm", "坐位体前屈cm",
    "引体仰卧个数", "年龄", "测试年级", "年"
]

for col in base_features:
    if col not in df.columns:
        df[col] = np.nan
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["肺活量体重指数"] = df["肺活量ml"] / df["体重kg"]

# 通用清洗
df = df.dropna(subset=["身高cm", "体重kg", "BMI", "肺活量ml"]).copy()
df = df[
    (df["身高cm"] >= 100) & (df["身高cm"] <= 220) &
    (df["体重kg"] >= 20) & (df["体重kg"] <= 150) &
    (df["BMI"] >= 10) & (df["BMI"] <= 50) &
    (df["肺活量ml"] > 0)
].copy()

all_features = base_features + ["肺活量体重指数"]

for col in all_features:
    med = df[col].median()
    if pd.isna(med):
        med = 0
    df[col] = df[col].fillna(med)

df.to_csv("cleaned_data.csv", index=False, encoding="utf-8-sig")
print("清洗后总样本：", len(df))

def make_models():
    m = {
        "线性回归": LinearRegression(),
        "随机森林": RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
    }
    if HAS_XGB:
        m["XGBoost"] = XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1
        )
    return m

def train_best(sub_df, target_col, features, task_key, task_name, standardize_groups=False):
    sub = sub_df.dropna(subset=[target_col]).copy()
    if len(sub) < 8:
        return None

    X = sub[features].astype(float)
    y_raw = sub[target_col].astype(float)

    group_stats = None
    global_mean = float(y_raw.mean())
    global_std = float(y_raw.std()) if len(y_raw) > 1 and y_raw.std() > 1e-6 else 1.0

    if standardize_groups:
        group_stats = {}
        for (g, grade), gdf in sub.groupby(["性别", "测试年级"]):
            std = float(gdf[target_col].std(ddof=0)) if len(gdf) > 1 else global_std
            if pd.isna(std) or std < 1e-6:
                std = global_std
            group_stats[(int(g), int(grade))] = {
                "mean": float(gdf[target_col].mean()),
                "std": std
            }
        y_model = []
        for _, row in sub.iterrows():
            key = (int(row["性别"]), int(row["测试年级"]))
            st = group_stats.get(key, {"mean": global_mean, "std": global_std})
            y_model.append((row[target_col] - st["mean"]) / st["std"])
        y_model = pd.Series(y_model, index=sub.index, dtype=float)
    else:
        y_model = y_raw

    idx = np.arange(len(sub))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42)

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y_model.iloc[train_idx]
    y_test_model = y_model.iloc[test_idx]
    y_test_raw = y_raw.iloc[test_idx]

    kf = KFold(n_splits=min(5, max(2, len(sub) // 20)), shuffle=True, random_state=42)
    rows = []
    models = make_models()
    best_name, best_score, best_model = None, -999, None

    for name, model in models.items():
        try:
            cv_r2 = cross_val_score(model, X, y_model, cv=kf, scoring="r2").mean()
            cv_mae_model = -cross_val_score(model, X, y_model, cv=kf, scoring="neg_mean_absolute_error").mean()
        except Exception:
            cv_r2, cv_mae_model = -9, 999

        model.fit(X_train, y_train)
        pred_model = model.predict(X_test)

        test_r2 = r2_score(y_test_model, pred_model)

        if standardize_groups:
            pred_raw = []
            for pos, i in enumerate(test_idx):
                row = sub.iloc[i]
                key = (int(row["性别"]), int(row["测试年级"]))
                st = group_stats.get(key, {"mean": global_mean, "std": global_std})
                pred_raw.append(pred_model[pos] * st["std"] + st["mean"])
            pred_raw = np.array(pred_raw)
            test_mae = mean_absolute_error(y_test_raw, pred_raw)
        else:
            pred_raw = pred_model
            test_mae = mean_absolute_error(y_test_raw, pred_raw)

        rows.append({
            "任务": task_name,
            "模型": name,
            "测试集R2": round(float(test_r2), 3),
            "测试集MAE": round(float(test_mae), 2),
            "交叉验证R2": round(float(cv_r2), 3),
            "交叉验证MAE": round(float(cv_mae_model), 2),
        })

        score = cv_r2 if np.isfinite(cv_r2) else -999
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    best_model.fit(X, y_model)
    return {
        "task_key": task_key,
        "task_name": task_name,
        "best_model_name": best_name,
        "model": best_model,
        "features": features,
        "metrics": rows,
        "sample_count": len(sub),
        "standardize_groups": standardize_groups,
        "group_stats": group_stats,
        "global_mean": global_mean,
        "global_std": global_std,
    }

models_bundle = {}
metrics_all = []

# 男生1000米
male = df[(df["性别"] == 1) & (df["耐力跑秒"].between(170, 360))].copy()
res = train_best(male, "耐力跑秒", all_features, "male_1000m", "男生1000米", standardize_groups=True)
if res:
    models_bundle["male_1000m"] = res
    metrics_all.extend(res["metrics"])
    print("男生1000米最佳：", res["best_model_name"], "样本：", res["sample_count"])

# 女生800米
female = df[(df["性别"] == 2) & (df["耐力跑秒"].between(170, 420))].copy()
res_f = train_best(female, "耐力跑秒", all_features, "female_800m", "女生800米", standardize_groups=True)
if res_f:
    models_bundle["female_800m"] = res_f
    metrics_all.extend(res_f["metrics"])
    print("女生800米最佳：", res_f["best_model_name"], "样本：", res_f["sample_count"])

# 50米跑
feat_50 = [c for c in all_features if c != "50M跑（s）"]
res_50 = train_best(df, "50M跑（s）", feat_50, "run_50m", "50米跑", standardize_groups=False)
if res_50:
    models_bundle["run_50m"] = res_50
    metrics_all.extend(res_50["metrics"])
    print("50米跑最佳：", res_50["best_model_name"], "样本：", res_50["sample_count"])

# BMI（排除身高、体重、BMI、肺活量体重指数，防数据泄漏）
feat_bmi = [c for c in all_features if c not in ["身高cm", "体重kg", "BMI", "肺活量体重指数"]]
res_bmi = train_best(df, "BMI", feat_bmi, "bmi", "BMI", standardize_groups=False)
if res_bmi:
    models_bundle["bmi"] = res_bmi
    metrics_all.extend(res_bmi["metrics"])
    print("BMI最佳：", res_bmi["best_model_name"], "样本：", res_bmi["sample_count"])

# 特征重要性
if "male_1000m" in models_bundle and hasattr(models_bundle["male_1000m"]["model"], "feature_importances_"):
    imp_vals = models_bundle["male_1000m"]["model"].feature_importances_
    imp_feats = models_bundle["male_1000m"]["features"]
else:
    rf_ref = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
    rf_ref.fit(male[all_features].astype(float), male["耐力跑秒"].astype(float))
    imp_vals = rf_ref.feature_importances_
    imp_feats = all_features

importance = sorted(
    [{"name": k, "value": round(float(v), 4)} for k, v in zip(imp_feats, imp_vals)],
    key=lambda x: x["value"], reverse=True
)

joblib.dump({
    "models": models_bundle,
    "importance": importance,
    "metrics": metrics_all
}, "model.pkl")

pd.DataFrame(metrics_all).to_csv("model_compare.csv", index=False, encoding="utf-8-sig")

# 初始化 SQLite
conn = sqlite3.connect("campus_sports.db")
df.to_sql("student_fitness", conn, if_exists="replace", index=False)

users = pd.DataFrame([
    {"username": "admin", "password": "123456", "role": "管理员", "real_name": "系统管理员"},
    {"username": "teacher", "password": "123456", "role": "体育教师", "real_name": "刘老师"},
    {"username": "student", "password": "123456", "role": "学生", "real_name": "侯志龙"},
])
users.to_sql("users", conn, if_exists="replace", index=False)

conn.execute("""
CREATE TABLE IF NOT EXISTS predict_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task TEXT,
    input_json TEXT,
    result REAL,
    created_at TEXT
)
""")
conn.commit()
conn.close()
print("已生成 campus_sports.db、model.pkl、model_compare.csv")
