"""
Agent 4: 用户流失预测 Agent
功能：用 RFM 特征训练模型，预测用户流失风险
"""
import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix


def predict_agent(rfm_df=None, input_path='data/processed/user_rfm.csv'):
    """
    主函数：训练用户流失预测模型
    """
    print("=" * 50)
    print("[Agent 4] 用户流失预测 Agent 启动")
    print("=" * 50)

    # 读取数据
    if rfm_df is None:
        print(f"\n[1/5] 从 {input_path} 读取 RFM 数据...")
        rfm_df = pd.read_csv(input_path)
        print(f"    读取成功: {len(rfm_df)} 个用户")
    else:
        print(f"\n[1/5] 使用传入数据: {len(rfm_df)} 个用户")

    # ========== 1. 准备特征和标签 ==========
    print("\n[2/5] 准备特征和标签...")

    X = rfm_df[['Recency', 'Frequency', 'Monetary']].copy()

    # 标签定义：R分数 <= 2 定义为"流失风险用户"
    # 数值越小越容易流失
    y = (rfm_df['R_Score'].astype(int) <= 2).astype(int)

    print(f"    特征: Recency, Frequency, Monetary")
    print(f"    正样本（流失风险）: {y.sum()} 人 ({y.sum()/len(y)*100:.1f}%)")
    print(f"    负样本（留存用户）: {(1-y).sum()} 人 ({(1-y).sum()/len(y)*100:.1f}%)")

    # ========== 2. 分割数据集 ==========
    print("\n[3/5] 分割训练集和测试集（8:2）...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    训练集: {len(X_train)} 条")
    print(f"    测试集: {len(X_test)} 条")

    # ========== 3. 训练模型 ==========
    print("\n[4/5] 训练随机森林模型...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("    训练完成！")

    # ========== 4. 评估模型 ==========
    print("\n    模型评估：")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # AUC
    auc = roc_auc_score(y_test, y_prob)
    print(f"    AUC: {auc:.3f}  （>0.7 为可用，>0.8 为良好）")

    # 分类报告
    print("\n    分类报告：")
    report = classification_report(y_test, y_pred, target_names=['留存', '流失'])
    print(report)

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    print(f"    混淆矩阵：")
    print(f"              预测留存  预测流失")
    print(f"    实际留存    {cm[0][0]:>6}  {cm[0][1]:>8}")
    print(f"    实际流失    {cm[1][0]:>6}  {cm[1][1]:>8}")

    # 特征重要性
    print("\n    特征重要性：")
    importance = pd.DataFrame({
        'Feature': ['Recency', 'Frequency', 'Monetary'],
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)

    for _, row in importance.iterrows():
        bar = '█' * int(row['Importance'] * 50)
        print(f"    {row['Feature']:<12} {row['Importance']:.3f} {bar}")

    # ========== 5. 预测所有用户 & 保存 ==========
    print("\n[5/5] 预测所有用户流失风险...")
    rfm_df['ChurnRisk'] = model.predict_proba(X)[:, 1]

    # 风险等级
    def risk_level(score):
        if score >= 0.7:
            return '高风险'
        elif score >= 0.4:
            return '中风险'
        else:
            return '低风险'

    rfm_df['RiskLevel'] = rfm_df['ChurnRisk'].apply(risk_level)

    # 保存带预测结果的RFM表
    os.makedirs('data/processed', exist_ok=True)
    rfm_df.to_csv('data/processed/user_rfm_with_risk.csv', index=False, encoding='utf-8-sig')
    print(f"    已保存: data/processed/user_rfm_with_risk.csv")

    # 保存模型
    os.makedirs('results/model', exist_ok=True)
    with open('results/model/churn_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print(f"    已保存: results/model/churn_model.pkl")

    # ========== 流失风险分布 ==========
    print("\n" + "=" * 50)
    print("流失风险分布：")
    risk_dist = rfm_df['RiskLevel'].value_counts()
    for level in ['低风险', '中风险', '高风险']:
        count = risk_dist.get(level, 0)
        pct = count / len(rfm_df) * 100
        print(f"  {level}: {count} 人 ({pct:.1f}%)")
    print("=" * 50)

    # 高风险用户数（重点运营对象）
    high_risk = (rfm_df['ChurnRisk'] >= 0.7).sum()
    print(f"\n建议：{high_risk} 名高风险用户需重点关注，建议发送定向召回活动。")

    return model, auc, rfm_df


if __name__ == '__main__':
    model, auc, rfm_df = predict_agent()
