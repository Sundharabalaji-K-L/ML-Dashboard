import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, r2_score)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import io

# ----------------- Load dataset -----------------
st.set_page_config(page_title="Telco Customer Churn Analysis", layout="wide")
st.title("Telco Customer Churn Analysis App")

@st.cache_data
def load_data():
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.fillna(df.median(numeric_only=True), inplace=True)
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})
    
    # Encode categorical variables
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if col != 'Churn':
            df[col] = pd.Categorical(df[col]).codes
    return df

df = load_data()
numeric_features = ['tenure','MonthlyCharges','TotalCharges']

# ----------------- Sidebar -----------------
option = st.sidebar.selectbox("Select Module", [
    "Home", "EDA", "Advanced EDA", "SVM", "Decision Tree", 
    "Logistic Regression", "Random Forest", "Polynomial Regression", 
    "Linear Regression", "XGBoost"
])

# ----------------- Home -----------------
if option=="Home":
    st.write("This app allows you to perform Exploratory Data Analysis and build various Machine Learning models to predict customer churn.")

# ----------------- EDA -----------------
elif option=="EDA":
    st.header("Exploratory Data Analysis")
    action = st.radio("Choose Action", ["Head", "Info", "Describe", "IsNull", "Duplicated"])
    if action=="Head":
        st.dataframe(df.head())
    elif action=="Info":
        buf = io.StringIO()
        df.info(buf=buf)
        st.text(buf.getvalue())
    elif action=="Describe":
        st.dataframe(df.describe())
    elif action=="IsNull":
        st.dataframe(df.isnull().sum().to_frame("Missing Values"))
    elif action=="Duplicated":
        st.write(f"Duplicated Rows: {df.duplicated().sum()}")

# ----------------- Advanced EDA -----------------
elif option=="Advanced EDA":
    st.header("Advanced EDA")
    analysis_type = st.selectbox("Analysis Type", ["Univariate", "Bivariate", "Multivariate"])
    chart_type = st.selectbox("Chart Type", ["Histogram", "Box", "Count", "Scatter", "Reg", "Correlation"])
    
    col1 = col2 = None
    if analysis_type in ["Univariate", "Bivariate"]:
        col1 = st.selectbox("Select Column 1", df.columns)
    if analysis_type=="Bivariate":
        col2 = st.selectbox("Select Column 2", df.columns)
    
    fig, ax = plt.subplots(figsize=(8,5))
    if analysis_type=="Univariate":
        if chart_type=="Histogram":
            sns.histplot(df[col1], kde=True, ax=ax)
        elif chart_type=="Box":
            sns.boxplot(y=df[col1], ax=ax)
        elif chart_type=="Count":
            sns.countplot(x=df[col1], ax=ax)
    elif analysis_type=="Bivariate":
        if chart_type=="Scatter":
            sns.scatterplot(x=df[col1], y=df[col2], ax=ax)
        elif chart_type=="Box":
            sns.boxplot(x=df[col1], y=df[col2], ax=ax)
        elif chart_type=="Reg":
            sns.regplot(x=df[col1], y=df[col2], ax=ax)
    elif analysis_type=="Multivariate" or chart_type=="Correlation":
        corr = df[numeric_features].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)


# ----------------- SVM -----------------
elif option=="SVM":
    st.header("SVM Classification")
    X = df[numeric_features]
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced", probability=True)
    model.fit(X_train_scaled, y_train)
    cm, cr, roc_fig = evaluate_classification(model, X_test_scaled, y_test)
    st.subheader("Confusion Matrix")
    st.dataframe(cm)
    st.subheader("Classification Report")
    st.dataframe(cr)
    st.pyplot(roc_fig)

# ----------------- Decision Tree -----------------
elif option=="Decision Tree":
    st.header("Decision Tree Classification")
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred), index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"])
    st.subheader("Confusion Matrix")
    st.dataframe(cm)
    fig, ax = plt.subplots(figsize=(15,8))
    plot_tree(model, feature_names=X.columns, class_names=['No','Yes'], filled=True, rounded=True, ax=ax)
    st.pyplot(fig)

# ----------------- Logistic Regression -----------------
elif option=="Logistic Regression":
    st.header("Logistic Regression")
    X = df[numeric_features]
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(solver='liblinear', max_iter=200)
    model.fit(X_train_scaled, y_train)
    cm, cr, roc_fig = evaluate_classification(model, X_test_scaled, y_test)
    st.subheader("Confusion Matrix")
    st.dataframe(cm)
    st.subheader("Classification Report")
    st.dataframe(cr)
    st.pyplot(roc_fig)

# ----------------- Random Forest -----------------
elif option=="Random Forest":
    st.header("Random Forest Classification")
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    cm, cr, roc_fig = evaluate_classification(model, X_test, y_test)
    st.subheader("Confusion Matrix")
    st.dataframe(cm)
    st.subheader("Classification Report")
    st.dataframe(cr)
    st.pyplot(roc_fig)

# ----------------- Polynomial Regression -----------------
elif option=="Polynomial Regression":
    st.header("Polynomial Regression (Churn Prediction)")
    X = df[['tenure','MonthlyCharges']]
    y = df['TotalCharges']
    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    st.write(f"R2 Score: {r2:.3f}")
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred)
    ax.set_xlabel("Actual TotalCharges")
    ax.set_ylabel("Predicted TotalCharges")
    ax.set_title("Polynomial Regression: Actual vs Predicted")
    st.pyplot(fig)

# ----------------- Linear Regression -----------------
elif option=="Linear Regression":
    st.header("Linear Regression (Churn Prediction)")
    X = df[['tenure','MonthlyCharges']]
    y = df['TotalCharges']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    st.write(f"R2 Score: {r2:.3f}")
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred)
    ax.set_xlabel("Actual TotalCharges")
    ax.set_ylabel("Predicted TotalCharges")
    ax.set_title("Linear Regression: Actual vs Predicted")
    st.pyplot(fig)

# ----------------- XGBoost -----------------
elif option=="XGBoost":
    st.header("XGBoost Classification")
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100)
    model.fit(X_train, y_train)
    cm, cr, roc_fig = evaluate_classification(model, X_test, y_test)
    st.subheader("Confusion Matrix")
    st.dataframe(cm)
    st.subheader("Classification Report")
    st.dataframe(cr)
    st.pyplot(roc_fig)
# ----------------- Function to evaluate classification models -----------------
def evaluate_classification(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred), index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"])
    cr = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f'ROC curve (AUC={roc_auc:.2f})')
    ax.plot([0,1],[0,1],'--',color='red')
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.set_title('ROC Curve')
    ax.legend()
    return cm, cr, fig
