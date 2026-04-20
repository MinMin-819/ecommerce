"""
电商用户行为多智能体分析系统 - 主入口
依次调用 5 个 Agent，完成全流程分析
"""
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.data_agent import data_cleaning_agent
from agents.rfm_agent import rfm_agent
from agents.funnel_agent import funnel_agent
from agents.predict_agent import predict_agent
from agents.qa_agent import qa_agent


def main():
    print("\n" + "=" * 60)
    print("   电商用户行为多智能体分析系统")
    print("   Multi-Agent E-commerce User Behavior Analysis System")
    print("=" * 60)

    # 存储每个 Agent 的输出，供下一个 Agent 使用
    df = None          # 清洗后数据
    rfm_df = None      # RFM 分层结果
    funnel_results = None  # 漏斗分析结果
    model = None       # 预测模型
    model_auc = None   # 模型 AUC

    # ===== Agent 1: 数据清洗 =====
    print("\n" + "-" * 60)
    print("▶ Agent 1/5: 数据清洗")
    print("-" * 60)
    df = data_cleaning_agent('data/raw/retail.xlsx')
    if df is None:
        print("❌ Agent 1 执行失败，程序终止")
        return

    # ===== Agent 2: RFM 用户分层 =====
    print("\n" + "-" * 60)
    print("▶ Agent 2/5: RFM 用户分层")
    print("-" * 60)
    rfm_df = rfm_agent(df=df)

    # ===== Agent 3: 业务分析 =====
    print("\n" + "-" * 60)
    print("▶ Agent 3/5: 业务分析（漏斗分析）")
    print("-" * 60)
    funnel_results = funnel_agent(df=df)

    # ===== Agent 4: 预测模型 =====
    print("\n" + "-" * 60)
    print("▶ Agent 4/5: 用户流失预测模型")
    print("-" * 60)
    model, model_auc, rfm_df = predict_agent(rfm_df=rfm_df)

    # ===== Agent 5: 报告生成 =====
    print("\n" + "-" * 60)
    print("▶ Agent 5/5: 生成分析报告")
    print("-" * 60)
    qa_agent(
        rfm_df=rfm_df,
        funnel_results=funnel_results,
        model_auc=model_auc
    )

    # ===== 完成 =====
    print("\n" + "=" * 60)
    print("   ✅ 全部分析完成！")
    print("=" * 60)
    print("\n📁 输出文件清单：")
    print("   data/processed/cleaned_data.csv       ← 清洗后的原始数据")
    print("   data/processed/user_rfm.csv           ← RFM分层结果")
    print("   data/processed/user_rfm_with_risk.csv ← 带流失预测的RFM表")
    print("   results/funnel_results.json          ← 业务分析结果")
    print("   results/model/churn_model.pkl         ← 预测模型")
    print("   results/reports/analysis_report.md    ← 分析报告")
    print("\n🚀 运行 streamlit run app.py 可启动可视化界面（需要先装依赖）")
    print("=" * 60)


if __name__ == '__main__':
    main()
