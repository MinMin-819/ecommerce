"""
Agent 3: 漏斗分析 & 业务分析 Agent
功能：分析国家分布、月度趋势、热销商品、复购率等
"""
import pandas as pd
import json
import os


def funnel_agent(df=None, input_path='data/processed/cleaned_data.csv'):
    """
    主函数：执行业务分析
    """
    print("=" * 50)
    print("[Agent 3] 业务分析 Agent 启动")
    print("=" * 50)

    # 读取数据
    if df is None:
        print(f"\n[1/4] 从 {input_path} 读取数据...")
        df = pd.read_csv(input_path, parse_dates=['InvoiceDate'])
        print(f"    读取成功: {len(df)} 行")
    else:
        print(f"\n[1/4] 使用传入数据: {len(df)} 行")

    # 存储所有分析结果
    results = {}

    # ========== 1. 各国销售分布 ==========
    print("\n[2/4] 分析各国销售分布...")
    country_sales = df.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False)
    results['country_top10'] = country_sales.head(10).to_dict()

    print("    销售金额 Top10 国家：")
    for i, (country, sales) in enumerate(country_sales.head(10).items(), 1):
        print(f"      {i}. {country}: £{sales:,.2f}")

    # ========== 2. 月度趋势 ==========
    print("\n[3/4] 分析月度销售趋势...")
    df['Month'] = df['InvoiceDate'].dt.to_period('M')
    monthly = df.groupby('Month').agg({
        'TotalPrice': 'sum',
        'Invoice': 'nunique',
        'Customer ID': 'nunique'
    }).reset_index()
    monthly.columns = ['Month', 'Revenue', 'OrderCount', 'UserCount']

    results['monthly'] = {
        'months': [str(m) for m in monthly['Month']],
        'revenue': monthly['Revenue'].tolist(),
        'orders': monthly['OrderCount'].tolist(),
        'users': monthly['UserCount'].tolist()
    }

    print("    月度趋势：")
    print("    " + "-" * 50)
    print(f"    {'月份':<12} {'销售额':>15} {'订单数':>10} {'用户数':>10}")
    print("    " + "-" * 50)
    for _, row in monthly.iterrows():
        print(f"    {str(row['Month']):<12} £{row['Revenue']:>13,.2f} {row['OrderCount']:>10} {row['UserCount']:>10}")

    # ========== 3. 热销商品 Top10 ==========
    print("\n    热销商品 Top10：")
    product_sales = df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False)
    results['product_top10'] = {k: v for k, v in product_sales.head(10).to_dict().items()}
    for i, (product, sales) in enumerate(product_sales.head(10).items(), 1):
        print(f"      {i}. {product[:40]}: £{sales:,.2f}")

    # ========== 4. 复购率分析 ==========
    print("\n[4/4] 分析复购率...")
    user_orders = df.groupby('Customer ID')['Invoice'].nunique()
    repeat_users = (user_orders > 1).sum()
    total_users = len(user_orders)
    repeat_rate = repeat_users / total_users * 100

    results['repeat_rate'] = round(repeat_rate, 2)
    results['total_users'] = int(total_users)
    results['repeat_users'] = int(repeat_users)

    # 按购买频次分布
    freq_dist = user_orders.value_counts().sort_index().head(10)
    results['frequency_distribution'] = freq_dist.to_dict()

    print(f"    总用户数: {total_users}")
    print(f"    复购用户: {repeat_users} ({repeat_rate:.1f}%)")
    print(f"    单次购买: {total_users - repeat_users} ({100 - repeat_rate:.1f}%)")

    print("\n    购买频次分布（购买X次的用户数）：")
    for freq, count in freq_dist.items():
        pct = count / total_users * 100
        print(f"      购买{freq}次: {count} 人 ({pct:.1f}%)")

    # 保存结果
    os.makedirs('results', exist_ok=True)
    output_path = 'results/funnel_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n    已保存至: {output_path}")

    # ========== 核心洞察 ==========
    print("\n" + "=" * 50)
    print("核心洞察：")
    print(f"  1. 主要市场在 {list(results['country_top10'].keys())[0]}，销售额 £{list(results['country_top10'].values())[0]:,.2f}")
    print(f"  2. 复购率 {repeat_rate:.1f}%，有一定用户粘性")
    top_product = list(results['product_top10'].keys())[0]
    print(f"  3. 最热销商品: {top_product[:30]}")
    print("=" * 50)

    return results


if __name__ == '__main__':
    results = funnel_agent()
