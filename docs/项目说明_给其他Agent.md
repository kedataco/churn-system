# churn-system 项目说明（给协作者 / Agent）

> 一句话：**基于真实电信用户数据的"用户分群 + 流失预测 + 大模型解读"系统**，
> Python 3.12，含模块化源码、Streamlit Web 界面、论文文档与真实产物。
> 作者：黄子昊（学号 23053049），本科毕业设计。

---

## 1. 技术栈与依赖

| 类别 | 依赖 |
|---|---|
| 语言 | Python 3.12（代码兼容 3.8+） |
| 数据处理 | pandas / numpy |
| 机器学习 | scikit-learn（KMeans、DecisionTree、RandomForest、PCA、StandardScaler） |
| 不平衡处理 | imbalanced-learn（SMOTE） |
| 可视化 | matplotlib / seaborn（中文字体 **SimHei**） |
| Web 界面 | streamlit |
| 大模型 | requests（OpenAI 兼容接口：DeepSeek / 豆包 / 通义千问） |

安装：`pip install -r requirements.txt`
（本机解释器：`C:\Users\24669\AppData\Local\Programs\Python\Python312\python.exe`；下载用清华源 `-i https://pypi.tuna.tsinghua.edu.cn/simple`）

---

## 2. 目录结构

```
churn-system/
├── data/user_info_screen.csv      原始数据集（GBK 编码，103,256 行 × 35 列，18.6MB）
├── src/
│   ├── config.py                  全局配置：路径 / RANDOM_STATE=42 / 中文字体 / 特征定义
│   ├── data_loader.py             数据加载（GBK）+ 概览输出
│   ├── preprocessing.py           清洗、异常与离群值剔除、衍生特征、标准化
│   ├── eda.py                     探索性可视化（7 组图）
│   ├── clustering.py              K-Means + 肘部法则 + PCA + 画像动态生成
│   ├── churn_model.py             决策树/随机森林 × SMOTE、评估、风险清单导出
│   ├── llm_client.py              大模型 API 封装（多提供商 / 超时重试 / mock 模式）
│   └── pipeline.py                全流程编排（run_all）
├── scripts/demo_llm.py            大模型模块演示脚本
├── app.py                         Streamlit Web 界面（5 个 tab）
├── run_analysis.py                命令行一键全流程入口
├── requirements.txt               依赖清单
├── output/
│   ├── figures/                   14 张图（真跑产出）
│   └── results/                   画像表 / 模型对比 / 指标 / 风险清单 / 模型 / meta
├── paper/                         论文 Markdown 源（六章 + 摘要 + 目录 + 核验表）
├── docs/                          答辩讲解手册、导师进度说明、本文件
└── 个人文件/                      ⚠️ 标注"agent不许看"，请勿读取
```

---

## 3. 输入数据（固定不变）

- 文件：`data/user_info_screen.csv`（**GBK 编码**，读时必须 `encoding='gbk'`）
- 规模：103,256 行 × 35 列；流失率 **1.4%**（`IS_LOST` 均值 0.014，严重不平衡）
- 关键字段：
  - 消费/等级：`ACCT_FEE`、`VIP_LVL`、`CREDIT_LEVEL`
  - 通话：`CALL_DURA`、`CALL_DAYS`、`CALLING_DAYS`、`CALLED_DAYS`、`CDR_NUM`
  - 流量：`TOTAL_FLUX`、`LOCAL_FLUX`、`GN_ROAM_FLUX`
  - 在网：`INNET_MONTH`
  - 属性：`CUST_SEX`(1男/2女/3未知)、`CERT_AGE`、`CONSTELLATION_DESC`、`MANU_NAME`、`OS_DESC`
  - 标签：`IS_LOST`（0/1）

---

## 4. 核心模块 API

### `src/config.py`
```python
PROJECT_ROOT, DATA_DIR, OUTPUT_DIR, FIG_DIR, RESULT_DIR, DATA_FILE
RANDOM_STATE = 42
CN_FONT = "SimHei"
setup_cn_font()                       # 设置 matplotlib 中文字体
CLUSTER_FEATURES = ["ACCT_FEE", "CALL_DURA", "TOTAL_FLUX", "INNET_MONTH"]
PRED_FEATURES = ["ACCT_FEE","CALL_DURA","TOTAL_FLUX","INNET_MONTH",
                 "VIP_LVL","CALL_DAYS","CALLING_DAYS","CALLED_DAYS"]
TARGET = "IS_LOST"
DERIVED_FEATURES = ["CALL_PER_DAY", "FLUX_PER_DAY", "CALL_PER_CDR"]
```

### `src/data_loader.py`
```python
load_raw_data(verbose=True) -> DataFrame    # GBK 读取 + info/head/describe/流失率
```

### `src/preprocessing.py`
```python
clean_data(df) -> DataFrame
    # 1) 数值列中位数填充；字符串列填"未知"
    # 2) 负值剔除
    # 3) CERT_AGE<=0 或 >100 剔除
    # 4) CALL_DAYS/CALLING_DAYS/CALLED_DAYS > 31 剔除
    # 5) 聚类特征按 99.9 分位截断（去极端离群，防 KMeans 出孤立簇）
feature_engineering(df) -> DataFrame        # 3 个衍生特征，带除零保护
standardize(X, scaler=None) -> (X_scaled, scaler)
```
**实测：103,256 → 101,671 条（剔除 1,585 条，1.54%）**

### `src/eda.py`
```python
plot_eda(df)      # 7 组图存 output/figures/
# gender_distribution / age_distribution / constellation_distribution /
# vip_fee_distribution / call_flux_relation / gender_fee_comparison / churn_comparison
```

### `src/clustering.py`
```python
elbow_method(df, features, k_max=10)     # 肘部法则，打印 K=1..10 的 WCSS
cluster_users(df, n_clusters=4) -> DataFrame
    # KMeans(n_clusters=4, random_state=42, n_init=10) + PCA 2D 可视化
    # 增加列：CLUSTER / PCA1 / PCA2 / CLUSTER_DESC
    # 导出 output/results/cluster_profiles.csv
build_profiles(profile_df) -> DataFrame
    # 按真实簇均值动态打分（消费0.4 通话0.2 流量0.2 在网0.2），
    # 规则：消费低+在网高→"潜在价值用户"；价值分≥3.2 高价值；≥1.6 中等；否则低价值
```

### `src/churn_model.py`
```python
prepare_data(df) -> (X_train_s, X_test_s, y_train, y_test, feat_names, scaler)  # 7:3 分层
train_models(df) -> (cmp_df, fitted_dict, (X_test, y_test), feat_names, scaler)
    # 决策树 / 随机森林 × 原始 / SMOTE 四组；打印并导出模型对比表
_metrics(y_true, y_pred, y_prob) -> {accuracy, precision, recall, f1, auc}
export_risk_list(df, model, scaler, top_n=500, cluster_col="CLUSTER_DESC") -> DataFrame
    # 全量预测概率降序 → output/results/high_risk_users.csv
```

### `src/llm_client.py`
```python
LLMClient(provider="deepseek"|"doubao"|"qwen"|"mock",
          api_key=None, base_url=None, model=None,
          timeout=30, max_retries=3, temperature=0.7)
chat(messages) -> str                       # 超时 + 指数退避重试（429/5xx）
generate_operation_report(summary: dict) -> str     # 运营分析报告
diagnose_user(user: dict) -> str                    # 单用户流失诊断
generate_marketing_copy(profiles: dict) -> str      # 分群营销文案
```
- 密钥走环境变量：`DEEPSEEK_API_KEY` / `DOUBAO_API_KEY`(+`DOUBAO_MODEL`) / `QWEN_API_KEY`
- `provider="mock"` 时用模板生成，**无需密钥即可跑通全流程**

### `src/pipeline.py`
```python
run_all(verbose=True) -> PipelineResult
# PipelineResult 属性：df / clustered / cmp / models / test / feat_names / scaler / risk
# 并写出 output/results/meta.json（cleaned_rows、lost_rate、updated_at）
```

---

## 5. 怎么运行

```bash
cd E:\Reasonix\global-workspace\churn-system

# ① 命令行跑全流程（约 40~60 秒，生成 14 图 + 5 结果文件）
python run_analysis.py

# ② Web 界面（http://localhost:8501）
streamlit run app.py

# ③ 大模型演示（mock，免密钥）
python scripts/demo_llm.py

# ④ 大模型真实调用
set DEEPSEEK_API_KEY=sk-xxx
python scripts/demo_llm.py deepseek
```
> 本机 `python` 可能是微软商店占位符，用完整路径最稳：
> `C:\Users\24669\AppData\Local\Programs\Python\Python312\python.exe`

---

## 6. 输出产物（均为真实运行结果）

**图表（output/figures/，14 张）**
`gender_distribution`、`age_distribution`、`constellation_distribution`、
`vip_fee_distribution`、`call_flux_relation`、`gender_fee_comparison`、`churn_comparison`、
`elbow_method`、`cluster_visualization`、`cluster_features`、`cluster_distribution`、
`confusion_matrix`、`roc_curve`、`feature_importance`（均 .png）

**结果（output/results/）**

| 文件 | 内容 |
|---|---|
| `cluster_profiles.csv` | 四类画像：真实均值、占比、价值分、标签、描述 |
| `model_comparison.csv` | 四组模型指标对比 |
| `metrics.json` | 同上的 JSON 版（供大模型 Prompt 用） |
| `high_risk_users.csv` | 高流失风险 Top500（USER_ID / 流失概率 / 风险等级 / 群组 / 月消费 / 在网时长） |
| `best_model_random_forest.joblib` | SMOTE 优化后的随机森林模型（68MB） |
| `meta.json` | `cleaned_rows` / `lost_rate` / `updated_at` |

**核心结果（可用来核对）**

| 项 | 值 |
|---|---|
| 清洗后样本 / 流失率 | 101,671 / 1.4%（测试集 1.42%） |
| 肘部法则 WCSS | K=1..10：406,684 / 267,078 / 212,489 / **178,835(K=4)** / 151,457 / 134,962 / 120,236 / 110,857 / 104,292 / 98,391 |
| 四类画像占比 | 高价值 8.26% · 中等 26.48% · 潜在 7.96% · 低价值 57.30% |
| 决策树(原始) | acc 0.9776 / P 0.2391 / R 0.2656 / F1 0.2516 / AUC 0.6267 |
| 随机森林(原始) | acc 0.9871 / P 0.6182 / R 0.2356 / F1 0.3411 / **AUC 0.8912** |
| 决策树(SMOTE) | acc 0.9654 / P 0.1787 / R 0.3995 / F1 0.2470 / AUC 0.6865 |
| 随机森林(SMOTE) | acc 0.9830 / P 0.4049 / **R 0.4180** / **F1 0.4114** / AUC 0.8916 |
| 特征重要性（RF+SMOTE） | CALL_DAYS 0.2154 · CALLED_DAYS 0.1691 · INNET_MONTH 0.1614 · CALLING_DAYS 0.1402 · TOTAL_FLUX 0.1298 · CALL_DURA 0.0949 · ACCT_FEE 0.0790 · VIP_LVL 0.0109 |

---

## 7. Web 界面（app.py）

5 个 tab：**数据概览 / 探索性可视化 / 用户聚类分群 / 流失预测 / 大模型智能分析**

**只读优先设计（重要）**：`run_analysis()` 先检查 `output/results/` 中 5 个必需文件
（`cluster_profiles.csv`、`model_comparison.csv`、`metrics.json`、`high_risk_users.csv`、`meta.json`）
+ 3 张关键图是否存在：
- **齐全 → 直接读取**（约 1~2 秒，不重算）
- **缺失 → 自动调用 `run_all()`** 生成后再展示

因此：**改代码/数据后想让网页更新，必须跑 `python run_analysis.py`**（命令行始终全量重跑）。

---

## 8. 设计要点 / 注意事项（改代码前先看）

1. **数据必须 GBK 读取**，否则中文列（星座/厂商/机型）乱码。
2. **中文字体**：Windows 用 `SimHei`；原代码写的是 macOS 的 `Arial Unicode MS`（已修正）。字体在 `config.setup_cn_font()`。
3. **除零保护**：`CALL_PER_DAY`/`FLUX_PER_DAY`/`CALL_PER_CDR` 用 `_safe_div`，分母为 0 时置 0。
4. **极端离群值必须剔除**（99.9 分位）：否则 K-Means 会被单个极端用户（通话 133 万秒）拉出"1 人簇"，画像失真。
5. **画像标签是动态生成的**（不是硬编码字典）：改数据后标签会自动变，这是设计特性。
6. **随机性固定**：`RANDOM_STATE = 42`（KMeans / train_test_split / SMOTE / RandomForest 全部固定）。
7. **大模型模块与机器学习完全解耦**：只读 `output/results/` 的量化结果，不直接碰 DataFrame。
8. **密钥不落盘**：只从环境变量或 Streamlit 侧边栏读。
9. **Streamlit 缓存**：`@st.cache_data` 是内存缓存，服务重启后清空——但因"只读优先"，重启也只读文件、秒开。
10. `个人文件/` 目录标注"agent不许看"，**请勿读取**。

---

## 9. 论文与代码的对应

- `paper/` 是论文 Markdown 源（六章 + 中英文摘要 + 目录 + `图表清单与数据一致性核验.md`）
- 论文中的**每一个数字和图表**都来自 `output/` 的真实运行结果，`图表清单与数据一致性核验.md` 有逐项对照表
- 最终 Word 文档由用户另行维护（不在本目录）

---

## 10. 常见任务速查

| 想做什么 | 怎么做 |
|---|---|
| 重新出全部图表和结果 | `python run_analysis.py` |
| 看系统界面 | `streamlit run app.py` |
| 试大模型模块（无密钥） | `python scripts/demo_llm.py` |
| 用真实大模型 | 设 `DEEPSEEK_API_KEY` 后 `python scripts/demo_llm.py deepseek` |
| 只重跑聚类 | 直接调 `clustering.cluster_users(df)` |
| 只用某个模型预测 | `churn_model.train_models(df)` 返回的 `fitted_dict` |
| 查某个数字的出处 | `paper/图表清单与数据一致性核验.md` |
