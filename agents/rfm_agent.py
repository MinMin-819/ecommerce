"""
Agent 2: RFM 用户分层 Agent
功能：基于用户的最近购买时间、购买频次、消费金额进行分层
"""
import pandas as pd
import os


def rfm_agent(df=None, input_path='data/processed/cleaned_data.csv'):
    """
    主函数：执行 RFM 用户分层

    参数:
        df: 如果已经在内存中有清洗后的数据，直接传入
        input_path: 否则从CSV文件读取

    返回:
        rfm_df: 包含RFM分值的DataFrame
    """
    print("=" * 50)
    print("[Agent 2] RFM 用户分层 Agent 启动")
    print("=" * 50)

    # 读取数据
    if df is None:
        print(f"\n[1/5] 从 {input_path} 读取数据...")
        df = pd.read_csv(input_path, parse_dates=['InvoiceDate'])
        print(f"    读取成功: {len(df)} 行")
    else:
        print(f"\n[1/5] 使用传入数据: {len(df)} 行")

    # 设置分析基准日期（数据集最后日期 + 1天）
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    print(f"\n[2/5] 分析基准日期: {snapshot_date.strftime('%Y-%m-%d')}")

    # 按用户聚合，计算 RFM
    print("\n[3/5] 计算每个用户的 RFM 值...")
    rfm = df.groupby('Customer ID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,  # R: 最后购买距今天数
        'Invoice': 'nunique',                                      # F: 购买次数（去重）
        'TotalPrice': 'sum'                                         # M: 消费总额
    }).reset_index()

    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    print(f"    共 {len(rfm)} 个用户")

    # RFM 统计信息
    print("\n    RFM 统计：")
    print(f"    R (最近购买天数):  均值={rfm['Recency'].mean():.1f}, 中位数={rfm['Recency'].median():.1f}")
    print(f"    F (购买次数):       均值={rfm['Frequency'].mean():.1f}, 中位数={rfm['Frequency'].median():.1f}")
    print(f"    M (消费金额):       均值={rfm['Monetary'].mean():.2f}, 中位数={rfm['Monetary'].median():.2f}")

    # 打分（1-5分，5分最好）
    print("\n[4/5] RFM 打分...")

    # R分数：天数越少分越高（最近购买的更好）
    rfm['R_Score'] = pd.qcut(rfm['Recency'], q=5, labels=[5, 4, 3, 2, 1], duplicates='drop')

    # F分数：次数越多分越高（用rank避免重复值问题）
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5])

    # M分数：金额越高分越高
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5])

    # 组合分数
    rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

    # 用户分层
    print("\n[5/5] 用户分层...")
    def segment(row):
        r, f, m = int(row['R_Score']), int(row['F_Score']), int(row['M_Score'])
        if r >= 4 and f >= 4 and m >= 4:
            return '高价值用户'
        elif r >= 4 and f <= 2:
            return '新用户'
        elif r <= 2 and f >= 4:
            return '流失风险用户'
        elif r <= 2 and f <= 2:
            return '流失用户'
        elif f >= 4:
            return '活跃用户'
        else:
            return '一般用户'

    rfm['Segment'] = rfm.apply(segment, axis=1)

    # 保存结果
    os.makedirs('data/processed', exist_ok=True)
    output_path = 'data/processed/user_rfm.csv'
    rfm.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n    已保存至: {output_path}")

    # 输出分层结果
    print("\n" + "=" * 50)
    print("用户分层结果：")
    print("-" * 30)
    segment_counts = rfm['Segment'].value_counts()
    for seg, count in segment_counts.items():
        pct = count / len(rfm) * 100
        print(f"  {seg}: {count} 人 ({pct:.1f}%)")

    print("-" * 30)
    print("各分层特征说明：")
    print("  高价值用户：R高+F高+M高 → VIP维护，专属优惠")
    print("  活跃用户：  F高        → 保持活跃，推新品")
    print("  新用户：    R高+F低    → 引导转化，提升频次")
    print("  流失风险：  R低+F高    → 流失预警，定向召回")
    print("  流失用户：  R低+F低    → 沉默用户，重新激活")
    print("  一般用户：  其他       → 日常运营")
    print("=" * 50)

    return rfm


if __name__ == '__main__':
    rfm_df = rfm_agent()
