import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
from datetime import datetime
import openai
from typing import Generator
import io

# Page configuration
st.set_page_config(
    page_title="TikTok & YouTube Trending Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #FF0050 0%, #FF4500 50%, #FF6B35 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .stChatMessage {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'analysis_summary' not in st.session_state:
    st.session_state.analysis_summary = ""


@st.cache_data
def load_tiktok_data():
    """Load TikTok trending hashtags data"""
    # Sample data structure matching Kaggle dataset: tag, year, rank, posts
    # Replace this with actual Kaggle data loading
    
    data = {
        'tag': ['fyp', 'viral', 'foryou', 'trending', 'comedy', 
                'fyp', 'viral', 'foryou', 'trending', 'comedy',
                'fyp', 'viral', 'foryou', 'trending', 'comedy',
                'fyp', 'viral', 'foryou', 'trending', 'comedy'],
        'year': [2022, 2022, 2022, 2022, 2022,
                 2023, 2023, 2023, 2023, 2023,
                 2024, 2024, 2024, 2024, 2024,
                 2025, 2025, 2025, 2025, 2025],
        'rank': [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
        'posts': [50000000, 48000000, 45000000, 42000000, 40000000,
                  65000000, 62000000, 58000000, 55000000, 52000000,
                  82000000, 78000000, 75000000, 70000000, 68000000,
                  105000000, 98000000, 95000000, 88000000, 85000000]
    }
    
    # To use actual Kaggle data, replace above with:
    # df = pd.read_csv('tiktok_trending_hashtags.csv')
    # return df
    
    return pd.DataFrame(data)


@st.cache_data
def load_youtube_data():
    """Load YouTube trending video statistics"""
    # Sample data structure matching Kaggle dataset
    # Replace this with actual Kaggle data loading
    
    np.random.seed(42)
    dates = pd.date_range('2022-01-01', '2025-12-01', freq='M')
    
    data = {
        'trending_date': dates,
        'views': np.random.randint(100000, 10000000, len(dates)),
        'likes': np.random.randint(5000, 500000, len(dates)),
        'comment_count': np.random.randint(500, 50000, len(dates)),
        'category_id': np.random.choice([1, 10, 20, 22, 24], len(dates))
    }
    
    df = pd.DataFrame(data)
    df['year'] = df['trending_date'].dt.year
    df['month'] = df['trending_date'].dt.month
    
    # Add growth trend
    df['views'] = df['views'] + (df.index * 50000)
    df['likes'] = df['likes'] + (df.index * 2500)
    df['comment_count'] = df['comment_count'] + (df.index * 250)
    
    # To use actual Kaggle data, replace above with:
    # df = pd.read_csv('USvideos.csv')  # or appropriate country file
    # df['trending_date'] = pd.to_datetime(df['trending_date'], format='%y.%d.%m')
    # return df
    
    return df


@st.cache_data
def perform_regression_analysis(df, x_col, y_col, degree=1):
    """Perform regression analysis and return model metrics"""
    X = df[[x_col]].values
    y = df[y_col].values
    
    if degree > 1:
        poly = PolynomialFeatures(degree=degree)
        X_poly = poly.fit_transform(X)
        model = LinearRegression()
        model.fit(X_poly, y)
        y_pred = model.predict(X_poly)
    else:
        model = LinearRegression()
        model.fit(X, y)
        y_pred = model.predict(X)
    
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    return model, r2, rmse, y_pred


def predict_future_values(model, last_value, steps_ahead, degree=1):
    """Predict future values based on trained model"""
    future_x = np.arange(last_value + 1, last_value + steps_ahead + 1).reshape(-1, 1)
    
    if degree > 1:
        poly = PolynomialFeatures(degree=degree)
        future_x_poly = poly.fit_transform(future_x)
        predictions = model.predict(future_x_poly)
    else:
        predictions = model.predict(future_x)
    
    return predictions


def create_trend_chart(df, x_col, y_col, title, predictions=None, future_years=None):
    """Create interactive trend visualization with predictions"""
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=df[x_col],
        y=df[y_col],
        mode='markers+lines',
        name='Historical Data',
        marker=dict(size=8, color='#667eea'),
        line=dict(color='#667eea', width=2)
    ))
    
    # Predictions
    if predictions is not None and future_years is not None:
        fig.add_trace(go.Scatter(
            x=future_years,
            y=predictions,
            mode='markers+lines',
            name='Predictions (2026-2027)',
            marker=dict(size=10, color='#f5576c', symbol='diamond'),
            line=dict(color='#f5576c', width=3, dash='dash')
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title=x_col.title(),
        yaxis_title=y_col.title(),
        template='plotly_dark',
        hovermode='x unified',
        height=500
    )
    
    return fig


def create_comparison_chart(tiktok_df, youtube_df):
    """Create platform comparison visualization"""
    # Aggregate data by year
    tiktok_yearly = tiktok_df.groupby('year')['posts'].sum().reset_index()
    youtube_yearly = youtube_df.groupby('year')['views'].sum().reset_index()
    
    # Normalize for comparison
    tiktok_yearly['normalized'] = (tiktok_yearly['posts'] - tiktok_yearly['posts'].min()) / (tiktok_yearly['posts'].max() - tiktok_yearly['posts'].min())
    youtube_yearly['normalized'] = (youtube_yearly['views'] - youtube_yearly['views'].min()) / (youtube_yearly['views'].max() - youtube_yearly['views'].min())
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=tiktok_yearly['year'],
        y=tiktok_yearly['normalized'],
        name='TikTok Growth',
        marker_color='#FF0050'
    ))
    
    fig.add_trace(go.Bar(
        x=youtube_yearly['year'],
        y=youtube_yearly['normalized'],
        name='YouTube Growth',
        marker_color='#FF0000'
    ))
    
    fig.update_layout(
        title='Platform Growth Comparison (Normalized)',
        xaxis_title='Year',
        yaxis_title='Normalized Growth Index',
        template='plotly_dark',
        barmode='group',
        height=500
    )
    
    return fig


def generate_analysis_summary(tiktok_results, youtube_results):
    """Generate comprehensive analysis summary for chat context"""
    summary = f"""
    ANALYSIS SUMMARY:
    
    TikTok Trending Analysis:
    - R² Score: {tiktok_results['r2']:.4f}
    - RMSE: {tiktok_results['rmse']:.2f}
    - Growth Trend: {'Increasing' if tiktok_results['trend_direction'] > 0 else 'Decreasing'}
    - 2026 Prediction: {tiktok_results['pred_2026']:,.0f} posts
    - 2027 Prediction: {tiktok_results['pred_2027']:,.0f} posts
    
    YouTube Trending Analysis:
    - R² Score: {youtube_results['r2']:.4f}
    - RMSE: {youtube_results['rmse']:.2f}
    - Growth Trend: {'Increasing' if youtube_results['trend_direction'] > 0 else 'Decreasing'}
    - 2026 Prediction: {youtube_results['pred_2026']:,.0f} views
    - 2027 Prediction: {youtube_results['pred_2027']:,.0f} views
    
    Key Insights:
    - Both platforms show {('positive' if tiktok_results['trend_direction'] > 0 and youtube_results['trend_direction'] > 0 else 'mixed')} growth trends
    - TikTok engagement has grown by approximately {((tiktok_results['pred_2027'] / tiktok_results['baseline']) - 1) * 100:.1f}% from baseline
    - YouTube viewership projected to reach {youtube_results['pred_2027']:,.0f} by 2027
    """
    return summary


def stream_chat_response(prompt: str, api_key: str) -> Generator[str, None, None]:
    """Stream OpenAI chat responses"""
    try:
        client = openai.OpenAI(api_key=api_key)
        
        messages = [
            {"role": "system", "content": f"""You are an expert data analyst specializing in social media trends. 
            You have access to the following analysis results:
            
            {st.session_state.analysis_summary}
            
            Provide insightful, data-driven responses about TikTok and YouTube trending patterns, 
            regression analysis results, and predictions for 2026-2027. Be specific with numbers 
            and trends when discussing the analysis."""},
        ]
        
        # Add chat history
        for msg in st.session_state.chat_history[-6:]:  # Last 6 messages for context
            messages.append({"role": msg["role"], "content": msg["content"]})
        
        messages.append({"role": "user", "content": prompt})
        
        stream = client.chat.completions.create(
            model="gpt-4",
            messages=messages,
            stream=True,
            temperature=0.7,
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"Error: {str(e)}"


# ======================
# MAIN APPLICATION
# ======================

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/combo-chart.png", width=80)
    st.title("⚙️ Settings")
    
    # OpenAI API Key Input
    st.subheader("🔑 OpenAI Configuration")
    api_key = st.text_input(
        "Enter your OpenAI API Key",
        type="password",
        help="Required for AI-powered chat analysis"
    )
    
    if api_key:
        st.success("✅ API Key configured!")
    else:
        st.warning("⚠️ Enter API key to enable chat")
    
    st.divider()
    
    # Analysis Settings
    st.subheader("📊 Analysis Settings")
    regression_degree = st.selectbox(
        "Regression Model",
        options=[1, 2, 3],
        format_func=lambda x: f"{'Linear' if x == 1 else f'Polynomial (degree {x})'}"
    )
    
    show_raw_data = st.checkbox("Show Raw Data", value=False)
    
    st.divider()
    
    st.markdown("""
    ### 📖 About
    This app analyzes TikTok and YouTube trending data 
    (2022-2025) and predicts future trends for 2026-2027 
    using regression analysis.
    
    **Data Sources:**
    - TikTok Trending Hashtags (Kaggle)
    - YouTube Video Statistics (Kaggle)
    """)

# Main Header
st.markdown('<h1 class="main-header">📊 TikTok & YouTube Trending Analysis</h1>', unsafe_allow_html=True)
st.markdown("### Regression Analysis & Predictions for 2026-2027")

# Load Data
with st.spinner("Loading datasets..."):
    tiktok_df = load_tiktok_data()
    youtube_df = load_youtube_data()

# Data Overview Section
st.header("📈 Data Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="TikTok Records",
        value=f"{len(tiktok_df):,}",
        delta="4 years of data"
    )

with col2:
    st.metric(
        label="YouTube Records",
        value=f"{len(youtube_df):,}",
        delta="4 years of data"
    )

with col3:
    st.metric(
        label="Time Period",
        value="2022-2025",
        delta="Historical"
    )

with col4:
    st.metric(
        label="Forecast Period",
        value="2026-2027",
        delta="+2 years"
    )

if show_raw_data:
    st.subheader("Raw Data Preview")
    tab1, tab2 = st.tabs(["TikTok Data", "YouTube Data"])
    
    with tab1:
        st.dataframe(tiktok_df, use_container_width=True)
    
    with tab2:
        st.dataframe(youtube_df, use_container_width=True)

# Regression Analysis Section
st.header("🔬 Regression Analysis")

# TikTok Analysis
st.subheader("🎵 TikTok Trending Analysis")

# Aggregate TikTok data by year
tiktok_yearly = tiktok_df.groupby('year').agg({
    'posts': 'sum',
    'tag': 'count'
}).reset_index()
tiktok_yearly.columns = ['year', 'total_posts', 'hashtag_count']

# Perform regression
tiktok_yearly['year_index'] = range(len(tiktok_yearly))
model_tiktok, r2_tiktok, rmse_tiktok, pred_tiktok = perform_regression_analysis(
    tiktok_yearly, 'year_index', 'total_posts', degree=regression_degree
)

# Predict 2026-2027
future_predictions_tiktok = predict_future_values(
    model_tiktok, 
    tiktok_yearly['year_index'].max(), 
    2, 
    degree=regression_degree
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("R² Score", f"{r2_tiktok:.4f}")
with col2:
    st.metric("RMSE", f"{rmse_tiktok:,.0f}")
with col3:
    growth_rate = ((tiktok_yearly['total_posts'].iloc[-1] / tiktok_yearly['total_posts'].iloc[0]) - 1) * 100
    st.metric("Growth Rate", f"{growth_rate:.1f}%")

# Create TikTok visualization
future_years_tiktok = [2026, 2027]
fig_tiktok = create_trend_chart(
    tiktok_yearly, 'year', 'total_posts',
    '🎵 TikTok Posts Trend & Predictions',
    predictions=future_predictions_tiktok,
    future_years=future_years_tiktok
)
st.plotly_chart(fig_tiktok, use_container_width=True)

# Display predictions
st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
st.markdown(f"""
**📊 TikTok Predictions:**
- **2026:** {future_predictions_tiktok[0]:,.0f} total posts
- **2027:** {future_predictions_tiktok[1]:,.0f} total posts
- **Projected Growth:** {((future_predictions_tiktok[1] / tiktok_yearly['total_posts'].iloc[-1]) - 1) * 100:.1f}% from 2025
""")
st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# YouTube Analysis
st.subheader("📺 YouTube Trending Analysis")

# Aggregate YouTube data by year
youtube_yearly = youtube_df.groupby('year').agg({
    'views': 'sum',
    'likes': 'sum',
    'comment_count': 'sum'
}).reset_index()

# Perform regression
youtube_yearly['year_index'] = range(len(youtube_yearly))
model_youtube, r2_youtube, rmse_youtube, pred_youtube = perform_regression_analysis(
    youtube_yearly, 'year_index', 'views', degree=regression_degree
)

# Predict 2026-2027
future_predictions_youtube = predict_future_values(
    model_youtube,
    youtube_yearly['year_index'].max(),
    2,
    degree=regression_degree
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("R² Score", f"{r2_youtube:.4f}")
with col2:
    st.metric("RMSE", f"{rmse_youtube:,.0f}")
with col3:
    growth_rate_yt = ((youtube_yearly['views'].iloc[-1] / youtube_yearly['views'].iloc[0]) - 1) * 100
    st.metric("Growth Rate", f"{growth_rate_yt:.1f}%")

# Create YouTube visualization
future_years_youtube = [2026, 2027]
fig_youtube = create_trend_chart(
    youtube_yearly, 'year', 'views',
    '📺 YouTube Views Trend & Predictions',
    predictions=future_predictions_youtube,
    future_years=future_years_youtube
)
st.plotly_chart(fig_youtube, use_container_width=True)

# Display predictions
st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
st.markdown(f"""
**📊 YouTube Predictions:**
- **2026:** {future_predictions_youtube[0]:,.0f} total views
- **2027:** {future_predictions_youtube[1]:,.0f} total views
- **Projected Growth:** {((future_predictions_youtube[1] / youtube_yearly['views'].iloc[-1]) - 1) * 100:.1f}% from 2025
""")
st.markdown('</div>', unsafe_allow_html=True)

# Platform Comparison
st.header("⚖️ Platform Comparison")
fig_comparison = create_comparison_chart(tiktok_df, youtube_df)
st.plotly_chart(fig_comparison, use_container_width=True)

# Generate analysis summary for chat
tiktok_results = {
    'r2': r2_tiktok,
    'rmse': rmse_tiktok,
    'trend_direction': tiktok_yearly['total_posts'].iloc[-1] - tiktok_yearly['total_posts'].iloc[0],
    'pred_2026': future_predictions_tiktok[0],
    'pred_2027': future_predictions_tiktok[1],
    'baseline': tiktok_yearly['total_posts'].iloc[0]
}

youtube_results = {
    'r2': r2_youtube,
    'rmse': rmse_youtube,
    'trend_direction': youtube_yearly['views'].iloc[-1] - youtube_yearly['views'].iloc[0],
    'pred_2026': future_predictions_youtube[0],
    'pred_2027': future_predictions_youtube[1],
    'baseline': youtube_yearly['views'].iloc[0]
}

st.session_state.analysis_summary = generate_analysis_summary(tiktok_results, youtube_results)

# Chat Interface
st.header("💬 AI Analysis Chat")
st.markdown("Ask questions about the trending analysis and predictions!")

if not api_key:
    st.warning("⚠️ Please enter your OpenAI API key in the sidebar to use the chat feature.")
else:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about the analysis..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and stream assistant response
        with st.chat_message("assistant"):
            response = st.write_stream(stream_chat_response(prompt, api_key))
        
        # Add assistant response to history
        st.session_state.chat_history.append({"role": "assistant", "content": response})

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #888; padding: 2rem;'>
    <p>📊 Powered by Streamlit | 🤖 OpenAI GPT-4 | 📈 Scikit-learn</p>
    <p>Data sources: Kaggle TikTok Trending Hashtags & YouTube Video Statistics</p>
</div>
""", unsafe_allow_html=True)
