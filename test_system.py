import time
import requests
import pandas as pd

BASE = "http://127.0.0.1:5000"

def run_case(name, method, url, **kwargs):
    start = time.time()
    resp = requests.request(method, BASE + url, timeout=10, **kwargs)
    cost = time.time() - start
    ok = resp.status_code == 200
    print(f"[{'通过' if ok else '失败'}] {name} | 状态码:{resp.status_code} | 耗时:{cost:.3f}秒")
    return {
        "测试项": name,
        "请求方法": method,
        "接口": url,
        "状态码": resp.status_code,
        "耗时(秒)": round(cost, 3),
        "结果": "通过" if ok else "失败",
        "响应": resp.json() if resp.headers.get("Content-Type","").startswith("application/json") else {}
    }, cost, resp

cases = []

print("=== 开始系统接口与性能测试 ===")
# 1. 首页
c1, t1, r1 = run_case("首页加载", "GET", "/")
cases.append(c1)

# 2. 登录
c2, t2, r2 = run_case(
    "用户登录", "POST", "/api/login",
    json={"username": "admin", "password": "123456"}
)
cases.append(c2)
assert r2.json().get("ok") is True, "登录失败"

# 3. 数据总览
c3, t3, r3 = run_case("数据总览与可视化", "GET", "/api/overview")
cases.append(c3)

# 4. 学生分页查询
c4, t4, r4 = run_case(
    "学生分页查询", "GET", "/api/students",
    params={"page": 1, "size": 10, "keyword": "", "gender": ""}
)
cases.append(c4)
assert len(r4.json().get("rows", [])) > 0, "学生数据为空"

# 5. 学生搜索
c5, t5, r5 = run_case(
    "学生条件搜索", "GET", "/api/students",
    params={"page": 1, "size": 10, "keyword": "北京", "gender": ""}
)
cases.append(c5)

# 6. 预测：男生1000米
c6, t6, r6 = run_case(
    "男生1000米预测", "POST", "/api/predict",
    json={
        "task": "male_1000m", "height": 175, "weight": 68, "bmi": 22.2,
        "vital": 4200, "run50": 7.8, "jump": 210, "sit": 10,
        "pullup": 8, "age": 16, "grade": 41
    }
)
cases.append(c6)
print("  预测结果：", r6.json())

# 7. 预测：女生800米
c7, t7, r7 = run_case(
    "女生800米预测", "POST", "/api/predict",
    json={
        "task": "female_800m", "height": 165, "weight": 55, "bmi": 20.2,
        "vital": 3000, "run50": 8.6, "jump": 185, "sit": 18,
        "pullup": 40, "age": 16, "grade": 41
    }
)
cases.append(c7)

# 8. 预测：50米跑
c8, t8, r8 = run_case(
    "50米跑预测", "POST", "/api/predict",
    json={
        "task": "run_50m", "height": 175, "weight": 68, "bmi": 22.2,
        "vital": 4200, "run50": 7.8, "jump": 210, "sit": 10,
        "pullup": 8, "age": 16, "grade": 41
    }
)
cases.append(c8)

# 9. 预测记录
c9, t9, r9 = run_case("预测记录查询", "GET", "/api/predict_logs")
cases.append(c9)

# 10. 用户列表
c10, t10, r10 = run_case("用户管理列表", "GET", "/api/users")
cases.append(c10)

df = pd.DataFrame(cases).drop(columns=["响应"])
df.to_csv("system_test_results.csv", index=False, encoding="utf-8-sig")

all_times = [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10]
print("\n=== 测试汇总 ===")
print(df.to_string(index=False))
print(f"\n平均响应时间：{sum(all_times)/len(all_times):.3f} 秒")
print(f"最大响应时间：{max(all_times):.3f} 秒")
print("满足论文“平均响应时间 3 秒以内”要求：", "是" if max(all_times) < 3 else "否")
print("测试结果已保存：system_test_results.csv")