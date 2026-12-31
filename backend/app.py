import os
import re
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, jsonify, request, send_file

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "campus_sports.db")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
FRONTEND_PATH = os.path.join(BASE_DIR, "frontend", "index.html")

app = Flask(__name__)

if not os.path.exists(MODEL_PATH) or not os.path.exists(DB_PATH):
    import sys
    import subprocess
    print("未检测到模型或数据库，正在自动训练初始化...")
    subprocess.run(
        [sys.executable, os.path.join(BASE_DIR, "train_model.py")],
        cwd=BASE_DIR,
        check=True
    )

bundle = joblib.load(MODEL_PATH)
models = bundle["models"]
importance = bundle["importance"]
metrics = bundle["metrics"]

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def parse_time_local(x):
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

def safe_float(v, ndigits=2):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        return round(float(v), ndigits)
    except Exception:
        return None

@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET,POST,PUT,DELETE,OPTIONS"
    return resp

@app.route("/")
def index():
    return send_file(FRONTEND_PATH)

@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json()
    conn = get_conn()
    row = conn.execute(
        "SELECT username, role, real_name FROM users WHERE username=? AND password=?",
        (data.get("username"), data.get("password"))
    ).fetchone()
    conn.close()
    if row:
        return jsonify({"ok": True, "username": row[0], "role": row[1], "real_name": row[2]})
    return jsonify({"ok": False, "message": "用户名或密码错误"}), 401

@app.route("/api/users")
def users_list():
    conn = get_conn()
    df = pd.read_sql_query("SELECT username, role, real_name FROM users", conn)
    conn.close()
    return jsonify(df.to_dict(orient="records"))

@app.route("/api/overview")
def overview():
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM student_fitness", conn)
    conn.close()

    for col in ["性别", "身高cm", "体重kg", "BMI", "肺活量ml", "50M跑（s）", "立定跳远cm",
                "坐位体前屈cm", "耐力跑秒", "引体仰卧个数", "测试年级"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    bins = list(range(12, 42, 2))
    labels = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins)-1)]

    male_df = df[df["性别"] == 1]
    female_df = df[df["性别"] == 2]

    def bmi_counts(sub):
        cut = pd.cut(sub["BMI"].dropna(), bins=bins, right=False)
        return cut.value_counts().reindex(cut.cat.categories).fillna(0).astype(int).tolist()

    grade_50 = df.groupby("测试年级")["50M跑（s）"].mean().dropna()
    height_vital = df[["身高cm", "肺活量ml"]].dropna().round(1).values.tolist()[:500]
    endurance_pull = df[["引体仰卧个数", "耐力跑秒"]].dropna().round(1).values.tolist()[:500]

    return jsonify({
        "total": int(len(df)),
        "male_count": int(len(male_df)),
        "female_count": int(len(female_df)),
        "avg_endurance": round(float(df["耐力跑秒"].mean()), 1) if df["耐力跑秒"].notna().any() else 0,
        "avg_bmi": round(float(df["BMI"].mean()), 1) if df["BMI"].notna().any() else 0,
        "bmi_labels": labels,
        "male_bmi_counts": bmi_counts(male_df),
        "female_bmi_counts": bmi_counts(female_df),
        "grade_labels": [str(g) for g in grade_50.index],
        "grade_50m": [round(float(v), 2) for v in grade_50.values],
        "height_vital": height_vital,
        "endurance_pull": endurance_pull,
        "importance": importance,
        "metrics": metrics,
    })

@app.route("/api/students")
def students_list():
    page = int(request.args.get("page", 1))
    size = int(request.args.get("size", 10))
    keyword = request.args.get("keyword", "").strip()
    gender = request.args.get("gender", "").strip()

    where = []
    params = []
    if keyword:
        where.append("(CAST(编号 AS TEXT) LIKE ? OR 出生地 LIKE ? OR 总分评价 LIKE ?)")
        like = f"%{keyword}%"
        params += [like, like, like]
    if gender in ["1", "2"]:
        where.append("性别 = ?")
        params.append(int(gender))

    sql_where = ("WHERE " + " AND ".join(where)) if where else ""

    conn = get_conn()
    total = conn.execute(f"SELECT COUNT(*) FROM student_fitness {sql_where}", params).fetchone()[0]
    offset = (page - 1) * size
    sql = f"""
        SELECT rowid as id, 编号, 年, 测试年级, 性别, 出生地,
               身高cm, 体重kg, BMI, 肺活量ml, "50M跑（s）" as run50,
               立定跳远cm, 坐位体前屈cm, "1000/800M跑" as run_text,
               耐力跑秒, 引体仰卧个数, 总分, 总分评价
        FROM student_fitness
        {sql_where}
        LIMIT ? OFFSET ?
    """
    df = pd.read_sql_query(sql, conn, params=params + [size, offset])
    conn.close()
    return jsonify({"total": int(total), "rows": df.fillna("").to_dict(orient="records")})

@app.route("/api/students", methods=["POST"])
def student_add():
    data = request.get_json()
    height = float(data.get("height", 170))
    weight = float(data.get("weight", 60))
    bmi = data.get("bmi")
    if not bmi:
        bmi = round(weight / ((height / 100) ** 2), 2)

    conn = get_conn()
    cur = conn.execute("""
        INSERT INTO student_fitness
        (编号, 年, 测试年级, 性别, 出生地, 身高cm, 体重kg, BMI, 肺活量ml,
         "50M跑（s）", 立定跳远cm, 坐位体前屈cm, 耐力跑秒, 引体仰卧个数, 总分评价)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.get("code", "NEW001"), 2024, int(data.get("grade", 41)), int(data.get("gender", 1)),
        data.get("city", "未知"), height, weight, float(bmi),
        float(data.get("vital", 3500)), float(data.get("run50", 8.0)),
        float(data.get("jump", 200)), float(data.get("sit", 10)),
        float(data.get("endurance", 260)), float(data.get("pullup", 5)),
        data.get("level", "及格")
    ))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return jsonify({"ok": True, "id": new_id})

@app.route("/api/students/<int:rowid>", methods=["DELETE"])
def student_delete(rowid):
    conn = get_conn()
    conn.execute("DELETE FROM student_fitness WHERE rowid=?", (rowid,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})

@app.route("/api/upload", methods=["POST"])
def upload_excel():
    if "file" not in request.files:
        return jsonify({"ok": False, "message": "没有上传文件"}), 400
    file = request.files["file"]
    if not file.filename.lower().endswith((".xlsx", ".xls")):
        return jsonify({"ok": False, "message": "请上传 Excel 文件"}), 400

    try:
        upload_df = pd.read_excel(file)
    except Exception as e:
        return jsonify({"ok": False, "message": f"读取失败：{e}"}), 400

    if "长跑秒数（s）" in upload_df.columns:
        upload_df["耐力跑秒"] = pd.to_numeric(upload_df["长跑秒数（s）"], errors="coerce")
    else:
        upload_df["耐力跑秒"] = np.nan

    if "1000/800M跑" in upload_df.columns:
        upload_df["耐力跑秒"] = upload_df["耐力跑秒"].fillna(
            upload_df["1000/800M跑"].apply(parse_time_local)
        )

    if "年" not in upload_df.columns:
        upload_df["年"] = 2024
    if "测试年级" not in upload_df.columns:
        upload_df["测试年级"] = 41
    if "性别" not in upload_df.columns:
        upload_df["性别"] = 1

    if "出生日期" in upload_df.columns:
        birth_year = upload_df["出生日期"].astype(str).str.extract(r"(\d{4})")[0]
        upload_df["年龄"] = pd.to_numeric(upload_df["年"], errors="coerce") - pd.to_numeric(birth_year, errors="coerce")
    elif "年龄" not in upload_df.columns:
        upload_df["年龄"] = 16

    num_cols = ["年", "测试年级", "性别", "身高cm", "体重kg", "BMI", "肺活量ml",
                "50M跑（s）", "立定跳远cm", "坐位体前屈cm", "耐力跑秒", "引体仰卧个数"]
    for col in num_cols:
        if col in upload_df.columns:
            upload_df[col] = pd.to_numeric(upload_df[col], errors="coerce")
        else:
            upload_df[col] = np.nan

    mask = upload_df["BMI"].isna() & upload_df["身高cm"].notna() & upload_df["体重kg"].notna()
    upload_df.loc[mask, "BMI"] = upload_df.loc[mask, "体重kg"] / ((upload_df.loc[mask, "身高cm"] / 100) ** 2)
    upload_df["肺活量体重指数"] = upload_df["肺活量ml"] / upload_df["体重kg"]

    if "编号" not in upload_df.columns:
        upload_df["编号"] = "UPLOAD"
    if "出生地" not in upload_df.columns:
        upload_df["出生地"] = "未知"
    if "总分评价" not in upload_df.columns:
        upload_df["总分评价"] = "未知"
    if "总分" not in upload_df.columns:
        upload_df["总分"] = 0

    conn = get_conn()
    db_cols = [r[1] for r in conn.execute("PRAGMA table_info(student_fitness)").fetchall()]
    for c in db_cols:
        if c not in upload_df.columns:
            upload_df[c] = None
    upload_df = upload_df[db_cols]
    upload_df.to_sql("student_fitness", conn, if_exists="append", index=False)
    conn.commit()
    count = len(upload_df)
    conn.close()

    return jsonify({
        "ok": True,
        "count": count,
        "message": f"成功导入 {count} 条数据，请在数据管理查看；如需更新预测模型，请重新运行 train_model.py"
    })
@app.route("/api/predict_logs")
def predict_logs():
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT id, task, input_json, result, created_at FROM predict_logs ORDER BY id DESC LIMIT 50",
        conn
    )
    conn.close()
    rows = []
    for _, r in df.iterrows():
        try:
            inp = json.loads(r["input_json"]) if r["input_json"] else {}
        except Exception:
            inp = {}
        rows.append({
            "id": int(r["id"]),
            "task": r["task"],
            "result": round(float(r["result"]), 2) if pd.notna(r["result"]) else 0,
            "created_at": r["created_at"],
            "height": inp.get("height", ""),
            "weight": inp.get("weight", ""),
            "run50": inp.get("run50", ""),
            "grade": inp.get("grade", ""),
        })
    return jsonify(rows)

@app.route("/api/student_profile/<sid>")
def student_profile(sid):
    sid = str(sid).strip()
    conn = get_conn()
    df_all = pd.read_sql_query("SELECT * FROM student_fitness", conn)
    df_stu = pd.read_sql_query(
        "SELECT * FROM student_fitness WHERE CAST(编号 AS TEXT) = ? ORDER BY 年, 测试年级",
        conn, params=[sid]
    )
    conn.close()

    if df_stu.empty:
        return jsonify({"ok": False, "message": f"未找到编号为 {sid} 的学生记录"}), 404

    num_cols = ["年", "测试年级", "性别", "身高cm", "体重kg", "BMI", "肺活量ml",
                "50M跑（s）", "立定跳远cm", "坐位体前屈cm", "耐力跑秒", "引体仰卧个数"]
    for df in [df_all, df_stu]:
        for c in num_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    latest = df_stu.iloc[-1]
    gender = int(latest["性别"]) if pd.notna(latest["性别"]) else 1
    grade = int(latest["测试年级"]) if pd.notna(latest["测试年级"]) else 41
    gender_text = "男" if gender == 1 else "女"

    group = df_all[(df_all["性别"] == gender) & (df_all["测试年级"] == grade)]
    if len(group) < 10:
        group = df_all[df_all["性别"] == gender]
    if len(group) < 10:
        group = df_all

    def percentile_score(col, val, reverse=False):
        if pd.isna(val):
            return 60
        s = pd.to_numeric(group[col], errors="coerce").dropna()
        if len(s) == 0:
            return 60
        if reverse:
            return round(float((s >= val).mean() * 100), 1)
        return round(float((s <= val).mean() * 100), 1)

    radar_cfg = [
        ("肺活量ml", "肺活量", False),
        ("50M跑（s）", "50米跑", True),
        ("立定跳远cm", "立定跳远", False),
        ("坐位体前屈cm", "坐位体前屈", False),
        ("引体仰卧个数", "力量项目", False),
        ("耐力跑秒", "耐力跑", True),
    ]
    radar = []
    for col, label, rev in radar_cfg:
        val = latest.get(col, np.nan)
        radar.append({
            "name": label,
            "value": percentile_score(col, val, rev) if pd.notna(val) else 60,
            "self": safe_float(val, 1),
            "avg": safe_float(group[col].mean(), 1) if col in group.columns else None
        })

    compare = [
        {"name": "身高", "self": safe_float(latest.get("身高cm"), 1), "avg": safe_float(group["身高cm"].mean(), 1), "unit": "cm"},
        {"name": "体重", "self": safe_float(latest.get("体重kg"), 1), "avg": safe_float(group["体重kg"].mean(), 1), "unit": "kg"},
        {"name": "BMI", "self": safe_float(latest.get("BMI"), 1), "avg": safe_float(group["BMI"].mean(), 1), "unit": ""},
        {"name": "肺活量", "self": safe_float(latest.get("肺活量ml"), 0), "avg": safe_float(group["肺活量ml"].mean(), 0), "unit": "ml"},
        {"name": "50米跑", "self": safe_float(latest.get("50M跑（s）"), 2), "avg": safe_float(group["50M跑（s）"].mean(), 2), "unit": "秒"},
        {"name": "立定跳远", "self": safe_float(latest.get("立定跳远cm"), 0), "avg": safe_float(group["立定跳远cm"].mean(), 0), "unit": "cm"},
        {"name": "坐位体前屈", "self": safe_float(latest.get("坐位体前屈cm"), 1), "avg": safe_float(group["坐位体前屈cm"].mean(), 1), "unit": "cm"},
        {"name": "耐力跑", "self": safe_float(latest.get("耐力跑秒"), 1), "avg": safe_float(group["耐力跑秒"].mean(), 1), "unit": "秒"},
    ]

    hist = df_stu.groupby("年", as_index=False).agg({
        "测试年级": "last",
        "耐力跑秒": "mean",
        "50M跑（s）": "mean",
        "BMI": "mean",
        "肺活量ml": "mean"
    }).sort_values("年")

    history = {
        "years": [str(int(y)) if pd.notna(y) else "" for y in hist["年"]],
        "endurance": [safe_float(v, 1) for v in hist["耐力跑秒"]],
        "run50": [safe_float(v, 2) for v in hist["50M跑（s）"]],
        "bmi": [safe_float(v, 1) for v in hist["BMI"]],
        "vital": [safe_float(v, 0) for v in hist["肺活量ml"]],
    }

    suggestions = []
    end_val = latest.get("耐力跑秒", np.nan)
    bmi_val = latest.get("BMI", np.nan)
    vital_val = latest.get("肺活量ml", np.nan)
    pull_val = latest.get("引体仰卧个数", np.nan)

    if pd.notna(end_val):
        if end_val <= 210:
            suggestions.append("耐力跑达到优秀水平，可保持每周 2-3 次有氧跑并适当提升配速。")
        elif end_val <= 250:
            suggestions.append("耐力跑处于良好/及格区间，建议加入间歇跑与呼吸节奏训练。")
        else:
            suggestions.append("耐力跑偏慢，建议循序渐进增加慢跑距离，避免测试前突击。")
    if pd.notna(bmi_val):
        if bmi_val < 18.5:
            suggestions.append("BMI 偏瘦，建议增加优质蛋白和主食摄入，配合力量训练。")
        elif bmi_val <= 23.9:
            suggestions.append("BMI 处于正常范围，继续保持均衡饮食和规律运动。")
        elif bmi_val <= 27.9:
            suggestions.append("BMI 超重，建议减少高糖高脂饮食，增加有氧运动。")
        else:
            suggestions.append("BMI 达到肥胖区间，建议制定科学减重计划并循序渐进运动。")
    if pd.notna(vital_val) and pd.notna(group["肺活量ml"].mean()):
        if vital_val >= group["肺活量ml"].mean():
            suggestions.append("肺活量高于同群体平均水平，心肺基础较好。")
        else:
            suggestions.append("肺活量低于同群体平均水平，建议加强深呼吸、游泳或长跑练习。")
    if pd.notna(pull_val) and pd.notna(group["引体仰卧个数"].mean()):
        if pull_val >= group["引体仰卧个数"].mean():
            suggestions.append("力量项目表现优于同群体平均，可继续保持。")
        else:
            suggestions.append("力量项目偏弱，建议每周安排 2 次核心与上肢/腰腹力量训练。")

    return jsonify({
        "ok": True,
        "student": {
            "编号": str(latest.get("编号", sid)),
            "年": int(latest["年"]) if pd.notna(latest["年"]) else 2024,
            "测试年级": grade,
            "性别": gender,
            "性别文本": gender_text,
            "出生地": str(latest.get("出生地", "未知")) if pd.notna(latest.get("出生地")) else "未知",
            "总分": safe_float(latest.get("总分"), 1),
            "总分评价": str(latest.get("总分评价", "未知")) if pd.notna(latest.get("总分评价")) else "未知",
        },
        "latest": {
            "height": safe_float(latest.get("身高cm"), 1) or 170,
            "weight": safe_float(latest.get("体重kg"), 1) or 60,
            "bmi": safe_float(latest.get("BMI"), 1) or 21,
            "vital": safe_float(latest.get("肺活量ml"), 0) or 3500,
            "run50": safe_float(latest.get("50M跑（s）"), 2) or 8.0,
            "jump": safe_float(latest.get("立定跳远cm"), 0) or 200,
            "sit": safe_float(latest.get("坐位体前屈cm"), 1) or 10,
            "pullup": safe_float(latest.get("引体仰卧个数"), 0) or 5,
            "endurance": safe_float(latest.get("耐力跑秒"), 1) or 250,
            "grade": grade,
            "gender": gender,
        },
        "radar": radar,
        "compare": compare,
        "history": history,
        "suggestions": suggestions,
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    task = data.get("task", "male_1000m")
    if task not in models:
        return jsonify({"error": f"任务 {task} 暂无可用模型"}), 400

    item = models[task]
    weight = float(data.get("weight", 60))
    vital = float(data.get("vital", 4000))
    height = float(data.get("height", 175))
    grade = int(data.get("grade", 41))
    gender = int(data.get("gender", 1 if task == "male_1000m" else (2 if task == "female_800m" else 1)))

    if task == "male_1000m":
        gender = 1
    elif task == "female_800m":
        gender = 2

    row = {
        "身高cm": height,
        "体重kg": weight,
        "BMI": float(data.get("bmi", round(weight / ((height / 100) ** 2), 2))),
        "肺活量ml": vital,
        "50M跑（s）": float(data.get("run50", 7.8)),
        "立定跳远cm": float(data.get("jump", 210)),
        "坐位体前屈cm": float(data.get("sit", 10)),
        "引体仰卧个数": float(data.get("pullup", 8)),
        "年龄": float(data.get("age", 16)),
        "测试年级": grade,
        "年": float(data.get("year", 2024)),
        "性别": gender,
        "肺活量体重指数": vital / weight if weight else 0,
    }

    X_new = pd.DataFrame([row])[item["features"]]
    pred_model = float(item["model"].predict(X_new)[0])

    if item.get("standardize_groups"):
        st = item["group_stats"].get((gender, grade), {
            "mean": item["global_mean"],
            "std": item["global_std"]
        })
        pred = pred_model * st["std"] + st["mean"]
    else:
        pred = pred_model

    unit = "秒" if task in ["male_1000m", "female_800m", "run_50m"] else ""
    extra = ""

    if task in ["male_1000m", "female_800m"]:
        m = int(pred // 60)
        s = int(round(pred % 60))
        if s == 60:
            m += 1
            s = 0
        extra = f"（约 {m}分{s:02d}秒）"

        if pred <= 210:
            level, advice = "优秀", "耐力水平优秀，可保持规律训练并适当增加强度。"
        elif pred <= 245:
            level, advice = "良好", "耐力良好，建议每周进行2-3次中长跑训练。"
        elif pred <= 270:
            level, advice = "及格", "耐力刚及格，建议加强有氧慢跑和呼吸节奏练习。"
        else:
            level, advice = "待提高", "耐力较弱，建议循序渐进增加跑量，避免突击测试。"
    elif task == "run_50m":
        if pred <= 7.2:
            level, advice = "优秀", "速度素质优秀，可加强爆发力保持。"
        elif pred <= 7.8:
            level, advice = "良好", "速度良好，建议加入短距离冲刺和核心训练。"
        elif pred <= 8.5:
            level, advice = "及格", "速度一般，建议多做折返跑和高抬腿练习。"
        else:
            level, advice = "待提高", "速度偏慢，建议加强步频和下肢力量训练。"
    else:
        if pred < 18.5:
            level, advice = "偏瘦", "建议增加优质蛋白摄入，配合力量训练。"
        elif pred < 24:
            level, advice = "正常", "体重正常，继续保持均衡饮食和运动。"
        elif pred < 28:
            level, advice = "超重", "建议控制高热量食物，增加有氧运动。"
        else:
            level, advice = "肥胖", "建议制定科学减重计划，循序渐进运动。"

    conn = get_conn()
    conn.execute(
        "INSERT INTO predict_logs (task, input_json, result, created_at) VALUES (?, ?, ?, ?)",
        (task, json.dumps(data, ensure_ascii=False), pred, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

    return jsonify({
        "task_name": item["task_name"],
        "model_name": item["best_model_name"],
        "value": round(pred, 2),
        "unit": unit,
        "extra": extra,
        "level": level,
        "advice": advice,
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
