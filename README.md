# Foreign Students Academic Satisfaction Regression Analysis AI Assistant 🎓

A Streamlit application that predicts and analyzes academic satisfaction of foreign students in Korea using regression analysis, with AI-powered interpretation through chat interface.

## Key Features

- 📊 **Data Analysis**: Analysis of 2,000 synthetic foreign student records
- 🤖 **Regression Model**: Linear regression model for predicting academic satisfaction
- 📈 **Visualization**: Various charts providing data insights
- 💬 **AI Chat**: Streaming responses using OpenAI GPT for result interpretation
- 📋 **Data Exploration**: Detailed dataset information and statistics

## Installation and Execution

### Running Locally

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run app.py
```

3. Open the automatically launched URL in your browser (default: http://localhost:8501)

4. Enter your OpenAI API Key in the sidebar

### Deploy to Streamlit Cloud

1. Upload these files to a GitHub repository:
   - `app.py`
   - `requirements.txt`

2. Visit [Streamlit Cloud](https://streamlit.io/cloud) and sign in

3. Click "New app" and connect your GitHub repository

4. After deployment, enter your OpenAI API Key in the sidebar

## Dataset Information

This application uses **synthetically generated data for demonstration purposes**.

### Features

**Continuous Variables:**
- `Korean_Proficiency`: Korean language proficiency score (0-100)
- `Tuition_Fee`: Tuition fee (thousand KRW)
- `Living_Cost`: Monthly living cost (thousand KRW)
- `Study_Hours`: Study hours per week
- `Part_Time_Hours`: Part-time work hours per week
- `Age`: Student age
- `Scholarship_Amount`: Monthly scholarship amount
- `Korean_Friends`: Number of Korean friends
- `Distance_From_Home`: Distance from home country (km)
- `Years_In_Korea`: Years of residence in Korea

**Categorical Variables (Dummy Encoded):**
- `Region_Asia`, `Region_Europe`, `Region_America`: Regional origin
- `Major_STEM`, `Major_Business`, `Major_Arts`: Major field
- `Housing_Dorm`, `Housing_Rental`: Housing type
- `Gender_Male`: Gender

**Target Variable:**
- `Satisfaction_Score`: Academic satisfaction score (10-100)

## How to Use

### 1. Dashboard Tab
- View model performance metrics (R², RMSE, MAE)
- Visualize key influential factors
- Check dataset composition and distribution

### 2. Visualization Tab
- Actual vs Predicted scatter plot
- Residual distribution and histogram
- Q-Q Plot for normality test
- Feature correlation heatmap
- Relationships between Korean proficiency, scholarship, and satisfaction

### 3. AI Chat Tab
- Analysis result interpretation using OpenAI GPT-4o-mini
- Real-time streaming responses
- Quick insights through sample questions

### 4. Data Tab
- Preview and download raw data
- Descriptive statistics and missing value information
- Detailed feature descriptions

## OpenAI API Key Setup

1. Visit [OpenAI Platform](https://platform.openai.com)
2. Sign in and select the "API Keys" menu
3. Click "Create new secret key"
4. Copy the generated key and paste it in the app sidebar

## Technology Stack

- **Frontend**: Streamlit
- **Data Analysis**: Pandas, NumPy
- **Machine Learning**: scikit-learn
- **Visualization**: Matplotlib, Seaborn
- **AI**: OpenAI GPT-4o-mini
- **Statistics**: SciPy

## Model Performance

The regression model achieves the following performance (with default settings):
- R² Score: ~0.90 (model explains approximately 90% of the data)
- RMSE: ~5.0
- MAE: ~4.0

## Key Insights

Analysis reveals the most influential factors on academic satisfaction:
1. ✅ **Korean Proficiency**: Higher Korean language skills increase satisfaction
2. ✅ **Scholarship**: Financial support positively impacts satisfaction
3. ✅ **Korean Friends**: Social network is important
4. ✅ **Study Hours**: More focus on academics increases satisfaction
5. ❌ **Part-Time Hours**: Excessive part-time work decreases satisfaction

## License

This project is created for educational and demonstration purposes.

## Contact

If you encounter any issues or have suggestions for improvements, please submit an issue.

---

**Powered by Streamlit & OpenAI GPT-4o-mini**
