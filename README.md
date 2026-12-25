# 🔮 Telco Customer Churn Prediction & Retention Intelligence

> **This is the first, team version.** A newer solo version with cross-validation, explainability and customer segments is here: [telco-churn-retention-intelligence](https://github.com/Rokaia-Rezk/telco-churn-retention-intelligence).

An end-to-end Machine Learning web application and executive analytics suite designed to predict customer churn risk for telecommunications companies and provide automated, actionable retention strategies.

---

## 🚀 Live Demo
You can test the live application here: [Streamlit Web App](https://telco-customer-churn-prediction-6maww7csk4lbdvmmtgziqh.streamlit.app/)

---

## 📌 Project Overview
Customer churn is a critical metric for subscription-based businesses. This project bridges raw data to executive business decisions through an end-to-end pipeline—combining data cleaning, advanced feature engineering, interactive multi-page Power BI dashboards, predictive classification modeling, and real-time deployment.

---

## 👥 The Powerhouse Team & Contributions
* **Rokaia Rezk:** End-to-End Machine Learning Pipeline (Data preprocessing, multi-category encoding, handling class imbalance with `class_weight='balanced'`, model training & evaluation, plus Full Frontend Development & Streamlit Deployment).
* **Nour:** Data Cleaning Pipeline (Resolving raw CSV quality issues, handling invalid rows, and standardizing labels).
* **Hagar:** Feature Engineering & Transformation (Structuring model-ready inputs and temporal grouping).
* **Menna:** Power BI Dashboards & DAX Measures (Building 4 comprehensive interactive report pages: Executive Overview, Customer Demographics, Services Breakdown, and Retention & Risk Predictive).
* **Ali:** UI/UX Design & Mobile Layout Experience (Crafting the cohesive lavender visual identity and mobile-optimized workflows for on-the-go decisions).
* **Yousef:** Presentation & Script Engineering (Structuring the project's core narrative and professional slide deck).

---

## 🧠 Deep Dive: Machine Learning & Modeling Pipeline
As the ML Engineer for this project, I engineered a robust, production-ready modeling pipeline from scratch:

1. **Advanced Data Preprocessing & Pipeline Integrity:**
   * Handled missing values, encoded categorical features effectively, and structured multi-category variables.
   * Applied feature scaling using `StandardScaler` **fitted exclusively on the training set** to strictly prevent data leakage and ensure real-world generalization.

2. **Handling Class Imbalance:**
   * Telecom datasets are inherently imbalanced (fewer churners vs. non-churners). To solve this, I optimized models using `class_weight='balanced'` to penalize misclassifications of minority classes, ensuring high recall for actual churners.

3. **Model Training & Evaluation:**
   * Experimented with and evaluated multiple classification algorithms, including **Logistic Regression**, **Random Forest**, and **Gradient Boosting**.
   * Selected and serialized the optimal performing model using `Joblib`, alongside scaling parameters and feature column maps (`model_columns.pkl`) to prevent feature mismatch in production.

4. **Real-Time Inference & Retention Logic:**
   * Integrated the serialized model with a custom-built **Streamlit Web Application** that evaluates customer inputs in real-time, calculates precise churn probabilities, and triggers automated, data-driven business retention actions.

---

## 🛠️ Tech Stack & Tools
* **Programming Language:** Python
* **Data Manipulation & Preprocessing:** Pandas, NumPy, Scikit-Learn
* **Machine Learning Model:** Logistic Regression, Random Forest, Gradient Boosting
* **Business Intelligence:** Power BI (DAX Measures, Interactive Dashboards)
* **Model Serialization:** Joblib
* **Deployment & UI:** Streamlit, Streamlit Community Cloud
* **Version Control:** Git & GitHub

---

## 📊 Key Project Features
* **Interactive Web App:** Real-time risk scoring with color-coded risk indicators and automated retention actions.
* **4-Page Power BI Suite:** Deep-dive executive overviews tracking revenue loss, contract distributions, and churn probabilities.
* **Production-Grade Guardrails:** Strict data pipeline matching between training and inference phases.

---

## 📂 Project Structure
```text
Telco-Customer-Churn-Prediction/
│
├── data/                                   # Raw and cleaned datasets
├── models/                                 # Serialized models, scalers, and columns (.pkl)
├── notebooks/                              # Jupyter notebooks for training and experiments
├── app.py                                  # Main Streamlit application
├── IBM Telco Customer Churn Analysis.pbix  # Power BI Dashboard file
├── Telco_Customer_Churn_Analix.pptx        # Presentation deck
├── requirements.txt                        # Project dependencies
└── README.md                               # Project documentation


⚙️ Local Installation & Setup
Clone the repository:

Bash
git clone [https://github.com/Rokaia-Rezk/telco-customer-churn-prediction.git](https://github.com/Rokaia-Rezk/telco-customer-churn-prediction.git)
cd telco-customer-churn-prediction
Install dependencies:

Bash
pip install -r requirements.txt
Run the Streamlit application:

Bash
streamlit run app.py
💡 Business Value & Impact
Helps telecom operators proactively identify high-risk customers before churn occurs.

Shifts strategy from reactive customer service to proactive, data-driven retention marketing.

Reduces customer acquisition costs by focusing retention budgets on vulnerable customer segments.

👩‍💻 Author
Rokaia Hassan Rezk

