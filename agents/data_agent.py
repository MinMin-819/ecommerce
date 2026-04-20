"""
Agent 1: 数据清洗 Agent
功能：读取原始Excel数据，清洗异常值，输出干净的CSV
"""
import pandas as pd
import os


def data_cleaning_agent(filepath='data/raw/retail.xlsx'):
    """
    主函数：执行完整的数据清洗流程

    参数:
        filepath: 原始数据文件路径

    返回:
        df: 清洗后的DataFrame
    """
    print("=" * 50)
    print("[Agent 1] 数据清洗 Agent 启动")
    print("=" * 50)

    # 1. 读取数据（优先读取第一张sheet）
    print("\n[1/6] 读取原始数据...")
    try:
        df = pd.read_excel(filepath, sheet_name=0)
        print(f"    原始数据: {len(df)} 行, {len(df.columns)} 列")
        print(f"    字段列表: {df.columns.tolist()}")
    except FileNotFoundError:
        print(f"    错误：找不到文件 {filepath}")
        print(f"    请把数据集重命名为 retail.xlsx 放到 data/raw/ 目录下")
        return None
    except Exception as e:
        print(f"    读取错误: {e}")
        return None

    # 2. 删除缺失Customer ID的行（无法做用户分析）
    print("\n[2/6] 删除无用户ID的记录...")
    before = len(df)
    df = df.dropna(subset=['Customer ID'])
    after = len(df)
    print(f"    删除 {before - after} 行（缺失Customer ID）")
    print(f"    剩余 {after} 行")

    # 3. 删除取消订单（Invoice 以 C 开头的是取消订单）
    print("\n[3/6] 删除取消订单...")
    before = len(df)
    # 先转成字符串，避免类型问题
    df['Invoice_str'] = df['Invoice'].astype(str)
    df = df[~df['Invoice_str'].str.startswith('C')]
    df = df.drop(columns=['Invoice_str'])
    after = len(df)
    print(f"    删除 {before - after} 行（取消订单）")
    print(f"    剩余 {after} 行")

    # 4. 删除异常数量和价格
    print("\n[4/6] 删除异常数量和价格...")
    before = len(df)
    df = df[df['Quantity'] > 0]
    df = df[df['Price'] > 0]
    after = len(df)
    print(f"    删除 {before - after} 行（异常数量/价格）")
    print(f"    剩余 {after} 行")

    # 5. 新增计算字段
    print("\n[5/6] 新增计算字段...")
    # 购买总金额
    df['TotalPrice'] = df['Quantity'] * df['Price']
    # 转换日期格式
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    # 提取日期
    df['Date'] = df['InvoiceDate'].dt.date
    # 提取月份
    df['Month'] = df['InvoiceDate'].dt.to_period('M')
    print(f"    新增字段: TotalPrice, Date, Month")

    # 6. 保存清洗后的数据
    print("\n[6/6] 保存清洗后数据...")
    os.makedirs('data/processed', exist_ok=True)
    output_path = 'data/processed/cleaned_data.csv'
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"    已保存至: {output_path}")

    # 打印数据摘要
    print("\n" + "=" * 50)
    print("清洗完成！数据概览：")
    print(f"  总记录数: {len(df)}")
    print(f"  用户数量: {df['Customer ID'].nunique()}")
    print(f"  商品种类: {df['StockCode'].nunique()}")
    print(f"  订单数量: {df['Invoice'].nunique()}")
    print(f"  日期范围: {df['InvoiceDate'].min()} ~ {df['InvoiceDate'].max()}")
    print(f"  总销售额: {df['TotalPrice'].sum():.2f}")
    print("=" * 50)

    return df


if __name__ == '__main__':
    # 直接运行此文件时执行清洗
    df = data_cleaning_agent()
