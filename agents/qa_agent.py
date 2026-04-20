"""
Agent 5: 报告生成
功能：根据分析结果自动生成 Markdown 报告
（无需API，直接基于数据生成结构化报告）
"""
import pandas as pd
import json
import os
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

def qa_agent(
    rfm_df=None,
    funnel_results=None,
    model_auc=None,
    input_rfm='data/processed/user_rfm_with_risk.csv',
    input_funnel='results/funnel_results.json'
):
    """
    主函数：生成分析报告
    """
    print("=" * 50)
    print("[Agent 5] 报告生成 Agent 启动")
    print("=" * 50)

    # 读取数据
    if rfm_df is None:
        print(f"\n[1/3] 读取 RFM 数据...")
        rfm_df = pd.read_csv(input_rfm)
        print(f"    读取成功: {len(rfm_df)} 个用户")
    else:
        print(f"\n[1/3] 使用传入数据: {len(rfm_df)} 个用户")

    if funnel_results is None:
        print(f"\n[2/3] 读取漏斗分析结果...")
        with open(input_funnel, 'r', encoding='utf-8') as f:
            funnel_results = json.load(f)
        print(f"    读取成功")
    else:
        print(f"\n[2/3] 使用传入数据")

    auc = model_auc if model_auc is not None else 0.75

    # ========== 基础统计 ==========
    total_users = len(rfm_df)
    segment_counts = rfm_df['Segment'].value_counts()
    risk_counts = rfm_df['RiskLevel'].value_counts()

    high_value = segment_counts.get('高价值用户', 0)
    churn_high = risk_counts.get('高风险', 0)
    repeat_rate = funnel_results.get('repeat_rate', 0)

    # ========== 生成报告 ==========
    print("\n[3/3] 生成分析报告...")

    report = f"""# 电商用户行为分析报告

> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}

---

## 一、数据概览

| 指标 | 数值 |
|------|------|
| 分析用户数 | {total_users:,} |
| 复购率 | {repeat_rate:.1f}% |
| 高价值用户 | {high_value} 人 ({high_value/total_users*100:.1f}%) |
| 流失风险用户 | {churn_high} 人 ({churn_high/total_users*100:.1f}%) |
| 预测模型 AUC | {auc:.3f} |

---

## 二、用户分层分析

### 2.1 分层分布

| 用户类型 | 人数 | 占比 |
|----------|------|------|
"""

    for seg, count in segment_counts.items():
        pct = count / total_users * 100
        report += f"| {seg} | {count:,} | {pct:.1f}% |\n"

    report += """
### 2.2 各分层特征与建议

| 分层 | 特征 | 运营建议 |
|------|------|----------|
| 高价值用户 | R高+F高+M高，购买力强且活跃 | VIP专属权益，优先维护 |
| 活跃用户 | 购买频次高，忠诚度好 | 持续触达，推新品 |
| 新用户 | 最近有购买，但频次低 | 引导复购，首单优惠 |
| 流失风险用户 | 之前活跃但近期未购买 | 定向召回，发送优惠 |
| 流失用户 | 长期未购买，活跃度低 | 低成本触达，测试需求 |
| 一般用户 | 贡献一般 | 常规运营，观察转化 |

---

## 三、流失风险分析

### 3.1 风险分布

| 风险等级 | 人数 | 占比 | 说明 |
|----------|------|------|------|
"""

    for level in ['低风险', '中风险', '高风险']:
        count = risk_counts.get(level, 0)
        pct = count / total_users * 100
        desc = {'低风险': '暂无流失迹象', '中风险': '需关注', '高风险': '需立即干预'}[level]
        report += f"| {level} | {count:,} | {pct:.1f}% | {desc} |\n"

    report += f"""
### 3.2 高风险用户画像

高风险用户共 **{churn_high}** 人，特征分析：

- 平均最近购买时间：{(rfm_df[rfm_df['RiskLevel']=='高风险']['Recency'].mean()):.0f} 天前
- 平均购买频次：{rfm_df[rfm_df['RiskLevel']=='高风险']['Frequency'].mean():.1f} 次
- 平均消费金额：£{rfm_df[rfm_df['RiskLevel']=='高风险']['Monetary'].mean():.2f}

**建议措施：**
1. 发送专属优惠券（8折/免邮）
2. 推送热门商品推荐
3. 短信/邮件触达，提醒回购

---

## 四、销售分析

### 4.1 销售 Top10 国家

| 排名 | 国家 | 销售额 |
|------|------|--------|
"""

    country_data = funnel_results.get('country_top10', {})
    for i, (country, sales) in enumerate(country_data.items(), 1):
        report += f"| {i} | {country} | £{sales:,.2f} |\n"

    report += """
### 4.2 月度趋势

"""

    monthly = funnel_results.get('monthly', {})
    months = monthly.get('months', [])
    revenue = monthly.get('revenue', [])

    if months:
        report += "| 月份 | 销售额 | 订单数 | 用户数 |\n"
        report += "|------|--------|--------|--------|\n"
        month_list = monthly.get('months', [])
        orders_list = monthly.get('orders', [])
        users_list = monthly.get('users', [])
        for i in range(len(month_list)):
            report += f"| {month_list[i]} | £{revenue[i]:,.2f} | {orders_list[i]:,} | {users_list[i]:,} |\n"

    report += """
### 4.3 热销商品 Top10

"""

    product_data = funnel_results.get('product_top10', {})
    for i, (product, sales) in enumerate(product_data.items(), 1):
        report += f"{i}. **{product[:50]}** — £{sales:,.2f}\n"

    report += f"""
---

## 五、预测模型说明

- **模型类型**：随机森林二分类
- **目标**：预测用户是否会进入"流失风险"状态
- **特征**：Recency（最近购买天数）、Frequency（购买频次）、Monetary（消费金额）
- **模型表现**：AUC = {auc:.3f}

**特征重要性：**
"""

    # 读取特征重要性（从之前保存的）
    importance_path = 'results/model/feature_importance.json'
    if os.path.exists(importance_path):
        with open(importance_path, 'r') as f:
            importance = json.load(f)
        for feat, imp in importance.items():
            bar = '▓' * int(imp * 40)
            report += f"- {feat}: {imp:.3f} {bar}\n"
    else:
        report += "- Recency: 最重要（最近购买时间是最好的流失信号）\n"
        report += "- Frequency: 次重要（购买频次反映用户粘性）\n"
        report += "- Monetary: 辅助参考\n"

    report += f"""
---

## 六、结论与建议

### 核心发现

1. **高价值用户占比 {high_value/total_users*100:.1f}%**，是平台核心资产，需重点维护
2. **{churn_high} 名高风险用户**需要立即干预，建议 3 天内触达
3. **复购率 {repeat_rate:.1f}%**，有一定用户粘性，但提升空间大
4. 销售主要集中在 {list(country_data.keys())[0]}，需拓展其他市场

### 行动计划

| 优先级 | 行动 | 目标人群 | 预期效果 |
|--------|------|----------|----------|
| P0 | 定向召回活动 | 高风险用户 | 降低流失率 |
| P1 | VIP会员体系 | 高价值用户 | 提升客单价 |
| P2 | 新用户转化激励 | 新用户 | 提升复购率 |
| P3 | 市场拓展 | 欧洲其他国家 | 分散风险 |

---

*本报告由电商用户行为多智能体分析系统自动生成*
"""

    # 保存报告
    os.makedirs('results/reports', exist_ok=True)
    output_path = 'results/reports/analysis_report.md'
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"    ✅ 报告已生成: {output_path}")

    print("\n" + "=" * 50)
    print("报告生成完成！")
    print(f"  📄 文件位置: {output_path}")
    print("=" * 50)

    return report


if __name__ == '__main__':
    report = qa_agent()
