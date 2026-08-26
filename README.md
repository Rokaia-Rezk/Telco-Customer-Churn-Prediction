🔮 Telco Customer Churn Prediction & Retention Intelligence

An end-to-end Machine Learning web application and executive analytics suite designed to predict customer churn risk for telecommunications companies and provide automated, actionable retention strategies.

🚀 Live Demo
You can test the live application here: [Streamlit Web App](https://telco-customer-churn-prediction-6maww7csk4lbdvmmtgziqh.streamlit.app/)

📌 Project Overview
Customer churn is a critical metric for subscription-based businesses. This project bridges raw data to executive business decisions through an end-to-end pipeline—combining data cleaning, advanced feature engineering, interactive multi-page Power BI dashboards, predictive classification modeling, and real-time deployment.

👥 The Powerhouse Team & Contributions
* **Rokaia Rezk:** End-to-End Machine Learning Pipeline (Data preprocessing, multi-category encoding, handling class imbalance with `class_weight='balanced'`, model training & evaluation, plus Full Frontend Development & Streamlit Deployment).
* **Nour:** Data Cleaning Pipeline (Resolving raw CSV quality issues, handling invalid rows, and standardizing labels).
* **Hagar:** Feature Engineering & Transformation (Structuring model-ready inputs and temporal grouping).
* **Menna:** Power BI Dashboards & DAX Measures (Building 4 comprehensive interactive report pages: Executive Overview, Customer Demographics, Services Breakdown, and Retention & Risk Predictive).
* **Ali:** UI/UX Design & Mobile Layout Experience (Crafting the cohesive lavender visual identity and mobile-optimized workflows for on-the-go decisions).
* **Yousef:** Presentation & Script Engineering (Structuring the project's core narrative and professional slide deck).

🛠️ Tech Stack & Tools
* **Programming Language:** Python
* **Data Manipulation & Preprocessing:** Pandas, NumPy, Scikit-Learn
* **Machine Learning Model:** Logistic Regression, Random Forest, Gradient Boosting
* **Business Intelligence:** Power BI (DAX Measures, Interactive Dashboards)
* **Model Serialization:** Joblib
* **Deployment & UI:** Streamlit, Streamlit Community Cloud
* **Version Control:** Git & GitHub

📊 Key Project Features
* **Interactive Web App:** Real-time risk scoring with color-coded risk indicators and automated retention actions.
* **4-Page Power BI Suite:** Deep-dive executive overviews tracking revenue loss, contract distributions, and churn probabilities.
* **Robust Preprocessing Pipeline:** Scaled features using `StandardScaler` fitted exclusively on training data to prevent data leakage.

📂 Project Structure
├── data/                      # Raw and cleaned datasets
├── models/                    # Serialized models, scalers, and columns (.pkl)
├── notebooks/                 # Jupyter notebooks for training and experiments
├── app.py                     # Main Streamlit application
├── IBM Telco Customer Churn Analysis.pbix  # Power BI Dashboard file
├── Telco_Customer_Churn_Analix.pptx        # Presentation deck
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
