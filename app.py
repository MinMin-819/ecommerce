"""
Streamlit 可视化界面
启动方式：streamlit run app.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
from openai import OpenAI
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

st.set_page_config(page_title="电商用户分析系统", layout="wide")

# ===== 页面标题 =====
st.title("📊 电商用户行为多智能体分析系统")
st.markdown("基于 UCI Online Retail II 数据集的全流程分析")

# ===== 加载数据 =====
@st.cache_data
def load_data():
    rfm = pd.read_csv('data/processed/user_rfm_with_risk.csv')
    with open('results/funnel_results.json', 'r', encoding='utf-8') as f:
        funnel = json.load(f)
    return rfm, funnel

try:
    rfm_df, funnel_results = load_data()
except FileNotFoundError:
    st.error("⚠️ 数据文件不存在，请先运行 main.py 生成数据")
    st.stop()

# ===== 侧边栏：概览统计 =====
st.sidebar.header("📈 核心指标")
total_users = len(rfm_df)
st.sidebar.metric("总用户数", f"{total_users:,}")

segment_counts = rfm_df['Segment'].value_counts()
high_value = segment_counts.get('高价值用户', 0)
st.sidebar.metric("高价值用户", f"{high_value:,} ({high_value/total_users*100:.1f}%)")

risk_counts = rfm_df['RiskLevel'].value_counts()
high_risk = risk_counts.get('高风险', 0)
st.sidebar.metric("高风险用户", f"{high_risk:,} ({high_risk/total_users*100:.1f}%)")

repeat_rate = funnel_results.get('repeat_rate', 0)
st.sidebar.metric("复购率", f"{repeat_rate:.1f}%")

# ===== Tab 布局 =====
tab1, tab2, tab3, tab5 = st.tabs(["用户分层", "流失风险", "销售分析", "AI问答"])

# ----- Tab 1: 用户分层 -----
with tab1:
    st.subheader("👥 用户分层分布")

    col1, col2 = st.columns(2)

    with col1:
        # 饼图
        fig_pie = px.pie(
            values=segment_counts.values,
            names=segment_counts.index,
            title="用户分层占比",
            color=segment_counts.index,
            color_discrete_map={
                '高价值用户': '#2ecc71',
                '活跃用户': '#3498db',
                '新用户': '#9b59b6',
                '流失风险用户': '#e74c3c',
                '流失用户': '#95a5a6',
                '一般用户': '#f39c12'
            }
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        # 柱状图
        fig_bar = px.bar(
            x=segment_counts.index,
            y=segment_counts.values,
            title="各分层用户数量",
            labels={'x': '用户分层', 'y': '用户数量'},
            color=segment_counts.index,
            color_discrete_map={
                '高价值用户': '#2ecc71',
                '活跃用户': '#3498db',
                '新用户': '#9b59b6',
                '流失风险用户': '#e74c3c',
                '流失用户': '#95a5a6',
                '一般用户': '#f39c12'
            }
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # RFM 分数分布
    st.subheader("📉 RFM 分数分布")
    col3, col4, col5 = st.columns(3)

    score_labels = [1, 2, 3, 4, 5]

    with col3:
        fig_r = px.bar(
            x=score_labels,
            y=[rfm_df[rfm_df['R_Score'] == s].shape[0] for s in score_labels],
            title="最近购买分数(R)",
            labels={'x': 'R分数', 'y': '用户数'}
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with col4:
        fig_f = px.bar(
            x=score_labels,
            y=[rfm_df[rfm_df['F_Score'] == s].shape[0] for s in score_labels],
            title="购买频次分数(F)",
            labels={'x': 'F分数', 'y': '用户数'}
        )
        st.plotly_chart(fig_f, use_container_width=True)

    with col5:
        fig_m = px.bar(
            x=score_labels,
            y=[rfm_df[rfm_df['M_Score'] == s].shape[0] for s in score_labels],
            title="消费金额分数(M)",
            labels={'x': 'M分数', 'y': '用户数'}
        )
        st.plotly_chart(fig_m, use_container_width=True)

# ----- Tab 2: 流失风险 -----
with tab2:
    st.subheader("⚠️ 流失风险分布")

    col1, col2 = st.columns(2)

    with col1:
        risk_order = ['低风险', '中风险', '高风险']
        risk_counts_ordered = rfm_df['RiskLevel'].value_counts().reindex(risk_order)
        fig_risk_pie = px.pie(
            values=risk_counts_ordered.values,
            names=risk_counts_ordered.index,
            title="流失风险分布",
            color=risk_counts_ordered.index,
            color_discrete_map={'低风险': '#2ecc71', '中风险': '#f39c12', '高风险': '#e74c3c'}
        )
        st.plotly_chart(fig_risk_pie, use_container_width=True)

    with col2:
        fig_risk_bar = px.bar(
            x=risk_counts_ordered.index,
            y=risk_counts_ordered.values,
            title="各风险等级用户数量",
            color=risk_counts_ordered.index,
            color_discrete_map={'低风险': '#2ecc71', '中风险': '#f39c12', '高风险': '#e74c3c'}
        )
        st.plotly_chart(fig_risk_bar, use_container_width=True)

    # 流失风险 vs RFM 分数
    st.subheader("🔍 风险与RFM关系")
    fig_scatter = px.scatter(
        rfm_df.sample(min(1000, len(rfm_df))),
        x='Recency',
        y='Frequency',
        color='RiskLevel',
        size='Monetary',
        color_discrete_map={'低风险': '#2ecc71', '中风险': '#f39c12', '高风险': '#e74c3c'},
        title="用户分布：最近购买天数 vs 购买频次（颜色=风险等级，点大小=消费金额）"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # 高风险用户明细
    st.subheader(f"🚨 高风险用户列表（共 {high_risk} 人）")
    high_risk_users = rfm_df[rfm_df['RiskLevel'] == '高风险'][
        ['CustomerID', 'Recency', 'Frequency', 'Monetary', 'ChurnRisk', 'Segment']
    ].sort_values('ChurnRisk', ascending=False).head(20)
    high_risk_users.columns = ['用户ID', '最近购买(天)', '购买次数', '消费金额', '流失风险', '用户分层']
    st.dataframe(high_risk_users, use_container_width=True)

# ----- Tab 3: 销售分析 -----
with tab3:
    st.subheader("🌍 销售 Top10 国家")

    country_data = funnel_results.get('country_top10', {})
    country_df = pd.DataFrame([
        {'国家': k, '销售额': v} for k, v in country_data.items()
    ])
    fig_country = px.bar(
        country_df.head(10),
        x='销售额',
        y='国家',
        orientation='h',
        title="各国销售金额（Top10）",
        color='销售额'
    )
    st.plotly_chart(fig_country, use_container_width=True)

    st.subheader("📅 月度销售趋势")
    monthly = funnel_results.get('monthly', {})
    if monthly.get('months'):
        month_df = pd.DataFrame({
            '月份': monthly['months'],
            '销售额': monthly['revenue'],
            '订单数': monthly['orders'],
            '用户数': monthly['users']
        })
        fig_monthly = px.line(
            month_df,
            x='月份',
            y='销售额',
            title="月度销售额趋势",
            markers=True
        )
        st.plotly_chart(fig_monthly, use_container_width=True)

    st.subheader("🏆 热销商品 Top10")
    product_data = funnel_results.get('product_top10', {})
    product_df = pd.DataFrame([
        {'商品': k[:50], '销售额': v} for k, v in list(product_data.items())[:10]
    ])
    st.dataframe(product_df, use_container_width=True)


# ----- Tab 5: AI 问答 -----
with tab5:
    st.subheader("智能问答")
    
    # 检查 API Key
    api_key = os.getenv('DEEPSEEK_API_KEY')
    
    if not api_key:
        st.warning("⚠️ 未配置 DeepSeek API Key，请在 .env 文件中设置 DEEPSEEK_API_KEY")
        st.stop()
    
    # 初始化 OpenAI 客户端
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )
    
    # 准备数据上下文
    context = f"""
    你是一个电商数据分析助手。以下是当前数据集的关键信息：
    
    ## 数据概览
    - 总用户数: {total_users:,}
    - 高价值用户: {high_value:,} ({high_value/total_users*100:.1f}%)
    - 高风险用户: {high_risk:,} ({high_risk/total_users*100:.1f}%)
    - 复购率: {repeat_rate:.1f}%
    
    ## 用户分层
    {segment_counts.to_string()}
    
    ## 流失风险分布
    {rfm_df['RiskLevel'].value_counts().to_string()}
    
    ## 销售 Top5 国家
    {list(country_data.items())[:5]}
    
    ## 热销商品 Top5
    {list(product_data.items())[:5]}
    
    请基于以上数据回答用户问题，回答要简洁专业。
    """
    
    # 初始化聊天历史
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # 显示历史消息
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # 输入框
    if prompt := st.chat_input("输入你的问题..."):
        # 显示用户消息
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # 调用 DeepSeek API
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                try:
                    response = client.chat.completions.create(
                        model="deepseek-chat",
                        messages=[
                            {"role": "system", "content": context},
                            {"role": "user", "content": prompt}
                        ],
                        max_tokens=1000
                    )
                    answer = response.choices[0].message.content
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"❌ 调用 API 失败: {str(e)}")
    
    # 清空对话按钮
    if st.button("清空对话"):
        st.session_state.messages = []
        st.rerun()

# ===== 底部 =====
st.markdown("---")
st.caption("电商用户行为多智能体分析系统 | 基于 UCI Online Retail II 数据集")
