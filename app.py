import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import openai
from typing import Generator
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Foreign Students Regression AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.markdown("### 🔑 OpenAI API Settings")
    
    # Get API key from secrets if available, otherwise empty
    default_api_key = st.secrets.get("openai", {}).get("api_key", "")
    
    api_key = st.text_input(
        "Enter your API Key", 
        type="password", 
        key="api_key_input",
        value=default_api_key,
        help="API key from Streamlit secrets will be auto-filled if configured"
    )
    
    st.markdown("---")
    st.markdown("### ℹ️ App Information")
    st.markdown("""
    This app performs regression analysis 
    on **Foreign Students in Korea data** 
    and interprets results through AI chat.
    
    **Key Features:**
    - 📊 Student data analysis & visualization
    - 🤖 Regression model training
    - 💬 AI-powered result interpretation
    - 📈 Interactive charts
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Model Parameters")
    test_size = st.slider("Test data ratio", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random State", 0, 100, 42)

# Create foreign student dataset
@st.cache_data
def create_foreign_student_dataset():
    """
    Create foreign student dataset for Korea
    Features: Nationality, grade, Korean proficiency, tuition, living cost, housing, scholarship, etc.
    Target variable: Academic satisfaction score (1-100)
    """
    np.random.seed(42)
    n_samples = 2000
    
    # Generate features
    data = {
        # Continuous variables
        'Korean_Proficiency': np.random.normal(60, 20, n_samples).clip(0, 100),  # Korean language ability (0-100)
        'Tuition_Fee': np.random.normal(5000, 1500, n_samples).clip(2000, 10000),  # Tuition (thousand KRW)
        'Living_Cost': np.random.normal(800, 200, n_samples).clip(400, 1500),  # Living cost (thousand KRW/month)
        'Study_Hours': np.random.normal(30, 10, n_samples).clip(5, 60),  # Study hours per week
        'Part_Time_Hours': np.random.normal(15, 8, n_samples).clip(0, 40),  # Part-time work hours per week
        'Age': np.random.normal(23, 3, n_samples).clip(18, 35).astype(int),  # Age
        'Scholarship_Amount': np.random.exponential(200, n_samples).clip(0, 1000),  # Scholarship (thousand KRW/month)
        'Korean_Friends': np.random.poisson(5, n_samples).clip(0, 20),  # Number of Korean friends
        'Distance_From_Home': np.random.exponential(2000, n_samples).clip(100, 10000),  # Distance from home country (km)
        'Years_In_Korea': np.random.exponential(1.5, n_samples).clip(0.5, 6),  # Years in Korea
        
        # Categorical variables (dummy encoding)
        'Region_Asia': np.random.binomial(1, 0.7, n_samples),  # Asian origin
        'Region_Europe': np.random.binomial(1, 0.15, n_samples),  # European origin
        'Region_America': np.random.binomial(1, 0.1, n_samples),  # American origin
        'Major_STEM': np.random.binomial(1, 0.4, n_samples),  # STEM major
        'Major_Business': np.random.binomial(1, 0.3, n_samples),  # Business major
        'Major_Arts': np.random.binomial(1, 0.2, n_samples),  # Arts/Humanities major
        'Housing_Dorm': np.random.binomial(1, 0.5, n_samples),  # Dormitory housing
        'Housing_Rental': np.random.binomial(1, 0.35, n_samples),  # Rental housing
        'Gender_Male': np.random.binomial(1, 0.55, n_samples),  # Male gender
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variable (academic satisfaction score)
    # Linear combination of various features + noise
    satisfaction = (
        0.3 * df['Korean_Proficiency'] +
        -0.002 * df['Tuition_Fee'] +
        -0.01 * df['Living_Cost'] +
        0.5 * df['Study_Hours'] +
        -0.3 * df['Part_Time_Hours'] +
        0.5 * df['Scholarship_Amount'] +
        1.5 * df['Korean_Friends'] +
        -0.001 * df['Distance_From_Home'] +
        3 * df['Years_In_Korea'] +
        5 * df['Housing_Dorm'] +
        3 * df['Major_STEM'] +
        2 * df['Major_Business'] +
        -2 * df['Region_Europe'] +
        30 +  # Base value
        np.random.normal(0, 5, n_samples)  # Noise
    )
    
    df['Satisfaction_Score'] = satisfaction.clip(10, 100)
    
    return df

# Load data and train model
@st.cache_data
def load_and_train_model(test_size, random_state):
    # Generate data
    df = create_foreign_student_dataset()
    
    # Split features and target
    X = df.drop('Satisfaction_Score', axis=1)
    y = df['Satisfaction_Score']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'train': {
            'r2': r2_score(y_train, y_pred_train),
            'rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'mae': mean_absolute_error(y_train, y_pred_train)
        },
        'test': {
            'r2': r2_score(y_test, y_pred_test),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'mae': mean_absolute_error(y_test, y_pred_test)
        }
    }
    
    return df, X, y, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test, model, metrics

# Load data and model
df, X, y, X_train, X_test, y_train, y_test, y_pred_train, y_pred_test, model, metrics = load_and_train_model(test_size, random_state)

# Generate analysis summary
def generate_analysis_summary():
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)
    
    summary = f"""
## Regression Analysis Results Summary

### Dataset Information
- Total number of students: {len(X):,}
- Number of features: {len(X.columns)}
- Training data: {len(X_train):,} students
- Test data: {len(X_test):,} students

### Model Performance Metrics

**Training Set:**
- R² Score: {metrics['train']['r2']:.4f}
- RMSE: {metrics['train']['rmse']:.4f}
- MAE: {metrics['train']['mae']:.4f}

**Test Set:**
- R² Score: {metrics['test']['r2']:.4f}
- RMSE: {metrics['test']['rmse']:.4f}
- MAE: {metrics['test']['mae']:.4f}

### Top 5 Important Features
"""
    for idx, row in feature_importance.head(5).iterrows():
        summary += f"\n{idx+1}. {row['Feature']}: {row['Coefficient']:.4f}"
    
    summary += f"""

### Model Interpretation
- Intercept: {model.intercept_:.4f}
- Total features: {len(model.coef_)}
- Model description: This model analyzes various factors affecting academic satisfaction of foreign students.
"""
    
    return summary, feature_importance

analysis_summary, feature_importance = generate_analysis_summary()

# Main header
st.markdown('<div class="main-header">🎓 Foreign Students Academic Satisfaction Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Regression Analysis and AI Interpretation for Foreign Students in Korea</div>', unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "📈 Visualization", "🤖 AI Chat", "📋 Data"])

# Tab 1: Dashboard
with tab1:
    st.markdown("## Model Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>R² Score (Test)</h3>
            <h1>{metrics['test']['r2']:.4f}</h1>
            <p>Coefficient of Determination</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <h3>RMSE (Test)</h3>
            <h1>{metrics['test']['rmse']:.4f}</h1>
            <p>Root Mean Squared Error</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <h3>MAE (Test)</h3>
            <h1>{metrics['test']['mae']:.4f}</h1>
            <p>Mean Absolute Error</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Top 10 Important Features")
        fig, ax = plt.subplots(figsize=(10, 8))
        top_features = feature_importance.head(10).sort_values('Coefficient')
        colors = ['#ff6b6b' if x < 0 else '#4ecdc4' for x in top_features['Coefficient']]
        ax.barh(range(len(top_features)), top_features['Coefficient'], color=colors)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['Feature'])
        ax.set_xlabel('Coefficient Value', fontsize=12)
        ax.set_title('Key Factors Affecting Satisfaction', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown("### 📊 Dataset Composition")
        fig, ax = plt.subplots(figsize=(8, 8))
        sizes = [len(X_train), len(X_test)]
        labels = [f'Training Data\n({len(X_train):,} students)', f'Test Data\n({len(X_test):,} students)']
        colors = ['#ff9999', '#66b3ff']
        explode = (0.05, 0)
        ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
               startangle=90, explode=explode, textprops={'fontsize': 12})
        ax.set_title('Train/Test Data Split', fontsize=14, fontweight='bold', pad=20)
        st.pyplot(fig)
        plt.close()
    
    st.markdown("---")
    
    # Additional statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📊 Satisfaction Distribution")
        st.metric("Average Satisfaction", f"{y.mean():.2f}")
        st.metric("Standard Deviation", f"{y.std():.2f}")
    
    with col2:
        st.markdown("### 🌏 Regional Distribution")
        asia_pct = df['Region_Asia'].mean() * 100
        europe_pct = df['Region_Europe'].mean() * 100
        america_pct = df['Region_America'].mean() * 100
        st.metric("Asia", f"{asia_pct:.1f}%")
        st.metric("Europe", f"{europe_pct:.1f}%")
        st.metric("America", f"{america_pct:.1f}%")
    
    with col3:
        st.markdown("### 🎓 Major Distribution")
        stem_pct = df['Major_STEM'].mean() * 100
        business_pct = df['Major_Business'].mean() * 100
        arts_pct = df['Major_Arts'].mean() * 100
        st.metric("STEM", f"{stem_pct:.1f}%")
        st.metric("Business", f"{business_pct:.1f}%")
        st.metric("Arts/Humanities", f"{arts_pct:.1f}%")

# Tab 2: Visualization
with tab2:
    st.markdown("## Detailed Analysis Charts")
    
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        st.markdown("### 📉 Actual vs Predicted (Test Data)")
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(y_test, y_pred_test, alpha=0.5, s=30, color='#3498db')
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
        ax.set_xlabel('Actual Satisfaction', fontsize=12)
        ax.set_ylabel('Predicted Satisfaction', fontsize=12)
        ax.set_title('Actual vs Predicted Satisfaction', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with viz_col2:
        st.markdown("### 📊 Residual Distribution (Test Data)")
        residuals = y_test - y_pred_test
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(y_pred_test, residuals, alpha=0.5, s=30, color='#e74c3c')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax.set_xlabel('Predicted Values', fontsize=12)
        ax.set_ylabel('Residuals', fontsize=12)
        ax.set_title('Residual Plot', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    st.markdown("---")
    
    viz_col3, viz_col4 = st.columns(2)
    
    with viz_col3:
        st.markdown("### 📈 Residual Histogram")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(residuals, bins=50, color='#9b59b6', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Residuals', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Residual Distribution', fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with viz_col4:
        st.markdown("### 🎯 Q-Q Plot (Normality Test)")
        from scipy import stats
        fig, ax = plt.subplots(figsize=(10, 6))
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title('Q-Q Plot', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    st.markdown("---")
    
    # Additional visualizations
    viz_col5, viz_col6 = st.columns(2)
    
    with viz_col5:
        st.markdown("### 📊 Korean Proficiency vs Satisfaction")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(df['Korean_Proficiency'], df['Satisfaction_Score'], alpha=0.3, s=20, color='#3498db')
        ax.set_xlabel('Korean Proficiency Score', fontsize=12)
        ax.set_ylabel('Satisfaction Score', fontsize=12)
        ax.set_title('Korean Proficiency vs Academic Satisfaction', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with viz_col6:
        st.markdown("### 📊 Scholarship vs Satisfaction")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(df['Scholarship_Amount'], df['Satisfaction_Score'], alpha=0.3, s=20, color='#2ecc71')
        ax.set_xlabel('Scholarship Amount (thousand KRW/month)', fontsize=12)
        ax.set_ylabel('Satisfaction Score', fontsize=12)
        ax.set_title('Scholarship vs Academic Satisfaction', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    st.markdown("---")
    st.markdown("### 📊 Feature Correlation Heatmap")
    
    # Select continuous variables only
    continuous_features = ['Korean_Proficiency', 'Tuition_Fee', 'Living_Cost', 'Study_Hours', 
                          'Part_Time_Hours', 'Scholarship_Amount', 'Korean_Friends', 
                          'Years_In_Korea', 'Satisfaction_Score']
    
    fig, ax = plt.subplots(figsize=(12, 10))
    correlation = df[continuous_features].corr()
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    st.pyplot(fig)
    plt.close()

# Tab 3: AI Chat
with tab3:
    st.markdown("## 💬 AI Analysis Assistant")
    
    if not api_key:
        st.warning("⚠️ Please enter your OpenAI API Key in the left sidebar.")
        st.info("""
        💡 **How to get an OpenAI API Key:**
        1. Visit https://platform.openai.com
        2. Sign in and navigate to API Keys
        3. Click 'Create new secret key'
        4. Copy the generated key and paste it in the sidebar
        """)
    else:
        # Configure OpenAI client
        client = openai.OpenAI(api_key=api_key)
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {
                    "role": "system",
                    "content": f"""You are an expert in educational data science and regression analysis. 
Help users understand the regression analysis results for academic satisfaction of foreign students in Korea.

Here are the current analysis results:

{analysis_summary}

Please answer questions professionally and clearly.
Provide insights about student policies or educational improvements when relevant."""
                }
            ]
        
        # Display chat history
        for message in st.session_state.messages:
            if message["role"] != "system":
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        
        # User input
        if prompt := st.chat_input("Ask anything about the analysis results..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate AI response (streaming)
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                full_response = ""
                
                try:
                    stream = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages
                        ],
                        stream=True,
                    )
                    
                    for chunk in stream:
                        if chunk.choices[0].delta.content is not None:
                            full_response += chunk.choices[0].delta.content
                            message_placeholder.markdown(full_response + "▌")
                    
                    message_placeholder.markdown(full_response)
                    
                except Exception as e:
                    full_response = f"❌ An error occurred: {str(e)}"
                    message_placeholder.markdown(full_response)
                
                # Save assistant response
                st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # Reset chat button
        col1, col2 = st.columns([1, 5])
        with col1:
            if st.button("🔄 Reset Chat", key="reset_chat"):
                st.session_state.messages = [st.session_state.messages[0]]  # Keep system message only
                st.rerun()
        
        # Sample questions
        st.markdown("---")
        st.markdown("### 💡 Sample Questions")
        sample_questions = [
            "What does the R² Score mean?",
            "What are the most influential factors on student satisfaction?",
            "How does Korean proficiency affect satisfaction?",
            "Is scholarship effective for improving student satisfaction?",
            "Does part-time work negatively impact satisfaction?",
            "What policy recommendations can improve student satisfaction?"
        ]
        
        cols = st.columns(2)
        for idx, question in enumerate(sample_questions):
            with cols[idx % 2]:
                if st.button(question, key=f"sample_q_{idx}"):
                    st.session_state.messages.append({"role": "user", "content": question})
                    st.rerun()

# Tab 4: Data
with tab4:
    st.markdown("## 📋 Dataset Information")
    
    data_tab1, data_tab2, data_tab3 = st.tabs(["Raw Data", "Statistics", "Feature Description"])
    
    with data_tab1:
        st.markdown("### Dataset Preview")
        st.dataframe(df.head(100), use_container_width=True)
        st.info(f"📊 Total of {len(df):,} student records available. (Showing top 100)")
        
        # Download data
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Full Dataset (CSV)",
            data=csv,
            file_name="foreign_students_data.csv",
            mime="text/csv",
        )
    
    with data_tab2:
        st.markdown("### 📈 Descriptive Statistics")
        st.dataframe(df.describe(), use_container_width=True)
        
        st.markdown("### 📊 Missing Values Information")
        missing_data = pd.DataFrame({
            'Feature': df.columns,
            'Missing Count': df.isnull().sum().values,
            'Missing Ratio (%)': (df.isnull().sum().values / len(df) * 100).round(2)
        })
        st.dataframe(missing_data, use_container_width=True)
    
    with data_tab3:
        st.markdown("### 📖 Feature Descriptions")
        
        st.markdown("#### Continuous Variables")
        feature_descriptions = {
            'Korean_Proficiency': 'Korean language proficiency score (0-100)',
            'Tuition_Fee': 'Tuition fee (thousand KRW per semester)',
            'Living_Cost': 'Monthly living cost (thousand KRW)',
            'Study_Hours': 'Study hours per week',
            'Part_Time_Hours': 'Part-time work hours per week',
            'Age': 'Student age',
            'Scholarship_Amount': 'Monthly scholarship amount (thousand KRW)',
            'Korean_Friends': 'Number of Korean friends',
            'Distance_From_Home': 'Distance from home country (km)',
            'Years_In_Korea': 'Years of residence in Korea'
        }
        
        for feature, description in feature_descriptions.items():
            st.markdown(f"**{feature}**: {description}")
        
        st.markdown("#### Categorical Variables (Dummy Encoded)")
        categorical_descriptions = {
            'Region_Asia': 'Asian origin (1: Yes, 0: No)',
            'Region_Europe': 'European origin (1: Yes, 0: No)',
            'Region_America': 'American origin (1: Yes, 0: No)',
            'Major_STEM': 'STEM major (1: Yes, 0: No)',
            'Major_Business': 'Business major (1: Yes, 0: No)',
            'Major_Arts': 'Arts/Humanities major (1: Yes, 0: No)',
            'Housing_Dorm': 'Dormitory housing (1: Yes, 0: No)',
            'Housing_Rental': 'Rental housing (1: Yes, 0: No)',
            'Gender_Male': 'Gender (1: Male, 0: Female)'
        }
        
        for feature, description in categorical_descriptions.items():
            st.markdown(f"**{feature}**: {description}")
        
        st.markdown("#### Target Variable")
        st.markdown("**Satisfaction_Score**: Academic satisfaction score (10-100)")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>🎓 Foreign Students Academic Satisfaction Regression Analysis AI Assistant</p>
    <p>Powered by Streamlit & OpenAI GPT-4o-mini</p>
    <p style='font-size: 0.8rem; margin-top: 1rem;'>
        ℹ️ This data is synthetically generated for demonstration purposes.
    </p>
</div>
""", unsafe_allow_html=True)
