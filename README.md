# 运营商用户行为分析与流失预测系统

基于某电信运营商真实脱敏用户数据（10 万+ 样本、35 维字段），综合传统机器学习与
大模型 API 的完整用户行为分析与流失预测系统。项目由学生独立完成，覆盖数据预处理、
探索性可视化、无监督用户分群、有监督流失预测、大模型智能分析全流程。

## 目录结构

```
churn-system/
├── data/                    # 固定数据集 user_info_screen.csv（不更换、不模拟）
├── src/
│   ├── config.py            # 路径/随机种子/字体/特征定义
│   ├── data_loader.py       # 数据加载与概览
│   ├── preprocessing.py     # 清洗/异常/离群/衍生特征/标准化
│   ├── eda.py               # 探索性可视化（7 组图）
│   ├── clustering.py        # K-Means + 肘部法则 + PCA + 真实画像
│   ├── churn_model.py       # 决策树/随机森林 × 原始/SMOTE + 评估与导出
│   ├── llm_client.py        # 大模型 API 封装（多提供商/mock/重试）
│   └── pipeline.py          # 一键全流程
├── scripts/demo_llm.py      # 大模型模块演示
├── app.py                   # Streamlit Web 界面
├── run_analysis.py          # 命令行入口
├── output/figures/          # 运行产出的图表
├── output/results/          # 画像表/风险清单/模型/指标
└── requirements.txt
```

## 快速开始

```bash
# 1. 安装依赖（建议 Python 3.8+）
pip install -r requirements.txt

# 2. 命令行运行全流程（生成图表与结果）
python run_analysis.py

# 3. Web 界面
streamlit run app.py

# 4. 大模型模块演示（默认 mock 模式，无需密钥）
python scripts/demo_llm.py
python scripts/demo_llm.py deepseek   # 真实模式，需设置 DEEPSEEK_API_KEY
```

## 大模型密钥配置（真实模式）

| 提供商 | 环境变量 | 说明 |
|--------|----------|------|
| DeepSeek | `DEEPSEEK_API_KEY` | 默认模型 deepseek-chat |
| 豆包(火山方舟) | `DOUBAO_API_KEY` + `DOUBAO_MODEL`(接入点ID) | — |
| 通义千问 | `QWEN_API_KEY` | 默认模型 qwen-plus |

未配置密钥时使用 `provider="mock"`（模拟模式）即可跑通全流程；密钥仅从环境变量或
界面侧边栏读取，不写入代码与文件。

## 固定数据集与可复现性

- 全程使用 `data/user_info_screen.csv`，不更换、不随机生成模拟数据；
- 全流程固定 `random_state=42`，实验结果可复现；
- 模型、指标、风险清单均以真实运行输出为准，与论文一一对应。

## 主要结果（真实运行）

- 清洗后样本：101,671；流失率 1.4%（严重类别不平衡）
- 聚类：肘部法则 K=4，四类画像（高价值/中等价值/潜在价值/低价值）
- 模型对比：随机森林+SMOTE 后流失用户召回率 0.236→0.418、F1 0.341→0.411、AUC≈0.89
