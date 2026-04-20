# 电商用户行为多智能体分析系统

基于 UCI Online Retail II 数据集的电商用户行为分析，包含数据清洗、RFM分层、漏斗分析、流失预测、报告生成完整流程。

## 项目结构

```
ecommerce_analysis/
├── data/
│   └── raw/
│       └── retail.xlsx        ← 原始数据放这里
├── agents/
│   ├── __init__.py
│   ├── data_agent.py         # Agent1: 数据清洗
│   ├── rfm_agent.py          # Agent2: RFM分层
│   ├── funnel_agent.py       # Agent3: 业务分析
│   ├── predict_agent.py      # Agent4: 流失预测
│   └── qa_agent.py           # Agent5: 报告生成
├── results/
│   ├── model/                # 预测模型
│   └── reports/              # 分析报告
├── app.py                    # Streamlit 可视化界面
├── main.py                   # 主入口
└── requirements.txt           # 依赖
```

## 快速开始

### 1. 安装依赖

```bash
cd ecommerce_analysis
pip install -r requirements.txt
```

### 2. 放入数据

从 [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) 下载数据集，重命名为 `retail.xlsx`，放到 `data/raw/` 目录下。

### 3. 运行分析

```bash
python main.py
```

### 4. 启动可视化界面

```bash
streamlit run app.py
```

然后浏览器打开 http://localhost:8501

## 五个 Agent 功能说明

| Agent | 功能 | 输出文件 |
|-------|------|----------|
| Agent1 | 数据清洗 | cleaned_data.csv |
| Agent2 | RFM用户分层 | user_rfm.csv |
| Agent3 | 漏斗分析 | funnel_results.json |
| Agent4 | 流失预测 | churn_model.pkl, user_rfm_with_risk.csv |
| Agent5 | 报告生成 | analysis_report.md |

## 数据集说明

- **来源**：UCI Machine Learning Repository
- **内容**：英国电商真实交易数据（2010-2011）
- **字段**：Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country
- **规模**：约10万条交易记录，4000+用户

## 依赖技术

- Python 3.8+
- Pandas 数据分析
- scikit-learn 机器学习
- Plotly 可视化
- Streamlit Web界面
- DeepSeek API（可选，问答功能）
