from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io, base64, pickle
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve, auc
)
import os
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from xgboost import XGBClassifier, DMatrix, train as xgb_train
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN
from sklearn.ensemble import VotingClassifier
import xgboost as xgb
import lightgbm as lgb
import os
from sklearn.ensemble import GradientBoostingClassifier



app = Flask(__name__)

# ----------------- Load dataset -----------------
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Columns for numeric/categorical distinction
num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()



# ----------------- Routes -----------------

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/eda", methods=["GET", "POST"])
def eda():
    result = None
    if request.method == "POST":
        action = request.form.get("action")
        if action == "head":
            result = df.head().to_html(classes="table table-striped")
        elif action == "info":
            buf = io.StringIO()
            df.info(buf=buf)
            result = f"<pre>{buf.getvalue()}</pre>"
        elif action == "describe":
            result = df.describe().to_html(classes="table table-striped")
        elif action == "isnull":
            result = df.isnull().sum().to_frame("Missing Values").to_html(classes="table table-striped")
        elif action == "duplicated":
            result = pd.DataFrame({"Duplicated Rows": [df.duplicated().sum()]}).to_html(classes="table table-striped")
    return render_template("eda.html", result=result)


@app.route("/advanced_eda", methods=["GET", "POST"])
def advanced_eda():
    plot_url = None
    columns = df.columns.tolist()
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if request.method == "POST":
        analysis_type = request.form.get("analysis_type")
        chart_type = request.form.get("chart_type")
        col1 = request.form.get("col1")
        col2 = request.form.get("col2")
        
        plt.figure(figsize=(8,5))
        try:
            if analysis_type == "univariate":
                if chart_type == "hist":
                    sns.histplot(df[col1], kde=True)
                elif chart_type == "box":
                    sns.boxplot(y=df[col1])
                elif chart_type == "count":
                    sns.countplot(x=df[col1])
            elif analysis_type == "bivariate":
                if chart_type == "scatter":
                    sns.scatterplot(x=df[col1], y=df[col2])
                elif chart_type == "box":
                    sns.boxplot(x=df[col1], y=df[col2])
                elif chart_type == "reg":
                    sns.regplot(x=df[col1], y=df[col2])
            elif analysis_type == "multivariate" or chart_type == "corr":
                corr = df[num_cols].corr()
                sns.heatmap(corr, annot=True, cmap='coolwarm')
        except Exception as e:
            return render_template("advanced_eda.html", columns=columns, plot_url=None, error_msg=str(e), num_cols=num_cols, cat_cols=cat_cols)
        
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plot_url = base64.b64encode(buf.getvalue()).decode()
        plt.close()
        
    return render_template("advanced_eda.html", columns=columns, plot_url=plot_url, num_cols=num_cols, cat_cols=cat_cols)

# ----------------- SVM Route -----------------df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})  # Encode target

X = df.drop("Churn", axis=1).select_dtypes(include=[np.number])
y = df["Churn"]

# ------------------ Global Preprocessing ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Utility: convert plot → base64
def plot_to_base64():
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()


# Utility: evaluate model
def evaluate_model(model, X_test, y_test, threshold=0.5):
    y_scores = model.decision_function(X_test)
    y_pred = (y_scores >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(y_test, y_pred, output_dict=True)

    # Confusion Matrix
    cm_html = pd.DataFrame(
        cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]
    ).to_html(classes="table table-striped")

    # Classification Report
    cr_html = pd.DataFrame(cr).transpose().to_html(classes="table table-striped")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="red", lw=2, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    roc_url = plot_to_base64()
    plt.close()

    return cm_html, cr_html, roc_url


@app.route("/svm", methods=["GET", "POST"])
def svm():
    step = request.form.get("step")
    result_confusion = None
    result_classification = None
    plot_url = None
    extra_plot_url = None
    message = None

    # 2. Baseline Model
    if step == "baseline":
        model = SVC(kernel="rbf", C=1, gamma="scale", probability=False)
        model.fit(X_train_scaled, y_train)
        result_confusion, result_classification, plot_url = evaluate_model(
            model, X_test_scaled, y_test
        )
        message = "Baseline SVM (RBF, C=1, gamma=scale)"

    # 4. Class Weight Balanced
    elif step == "balanced":
        model = SVC(kernel="rbf", C=1, gamma="scale", class_weight="balanced")
        model.fit(X_train_scaled, y_train)
        result_confusion, result_classification, plot_url = evaluate_model(
            model, X_test_scaled, y_test
        )
        message = "SVM with class_weight='balanced'"

    # 5–6. Hyperparameter Tuning (GridSearchCV)
    elif step == "tuning":
        param_grid = {
            "C": [0.1, 1, 10],
            "gamma": ["scale", 0.1, 0.01],
            "kernel": ["linear", "rbf"],
        }
        grid = GridSearchCV(SVC(), param_grid, cv=3, scoring="f1", n_jobs=-1)
        grid.fit(X_train_scaled, y_train)
        best_model = grid.best_estimator_
        result_confusion, result_classification, plot_url = evaluate_model(
            best_model, X_test_scaled, y_test
        )
        message = f"Best Params: {grid.best_params_}, Best Score: {grid.best_score_:.3f}"

    # 7–8. Best Threshold Search
    elif step == "threshold":
        model = SVC(kernel="rbf", C=1, gamma="scale", probability=False)
        model.fit(X_train_scaled, y_train)
        y_scores = model.decision_function(X_test_scaled)
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_scores)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls)

        plt.figure(figsize=(6, 5))
        plt.plot(thresholds, precisions[:-1], "b--", label="Precision")
        plt.plot(thresholds, recalls[:-1], "g--", label="Recall")
        plt.plot(thresholds, f1_scores[:-1], "r-", label="F1 Score")
        plt.axvline(x=0.4025, color="black", linestyle="--", label="Best Th=0.4025")
        plt.xlabel("Threshold")
        plt.ylabel("Score")
        plt.title("Precision/Recall/F1 vs Threshold")
        plt.legend()
        extra_plot_url = plot_to_base64()
        plt.close()

        result_confusion, result_classification, plot_url = evaluate_model(
            model, X_test_scaled, y_test, threshold=0.4025
        )
        message = "Evaluation at Best Threshold = 0.4025"

    # 9–11. SMOTE + Extended Tuning
    elif step == "smote":
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train_scaled, y_train)

        param_grid = {
            "C": [0.01, 0.1, 1, 10, 100],
            "gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1],
            "kernel": ["linear", "rbf", "poly", "sigmoid"],
            "degree": [2, 3],
            "coef0": [0, 1],
            "shrinking": [True, False],
        }
        grid = GridSearchCV(SVC(class_weight="balanced"), param_grid, cv=3, n_jobs=-1)
        grid.fit(X_res, y_res)
        best_model = grid.best_estimator_
        result_confusion, result_classification, plot_url = evaluate_model(
            best_model, X_test_scaled, y_test, threshold=0.4025
        )
        message = f"SMOTE + Best Params: {grid.best_params_}, Best Score: {grid.best_score_:.3f}"

    # 12. Decision Boundary (2 features)
    elif step == "decision_boundary":
        feat1, feat2 = "tenure", "MonthlyCharges"
        X_two = df[[feat1, feat2]]
        y_two = df["Churn"]
        X_train2, X_test2, y_train2, y_test2 = train_test_split(
            X_two, y_two, test_size=0.2, random_state=42, stratify=y_two
        )
        scaler2 = StandardScaler()
        X_train2_scaled = scaler2.fit_transform(X_train2)
        X_test2_scaled = scaler2.transform(X_test2)

        model = SVC(kernel="rbf", C=1, gamma="scale")
        model.fit(X_train2_scaled, y_train2)

        # Decision boundary plot
        x_min, x_max = X_train2_scaled[:, 0].min() - 1, X_train2_scaled[:, 0].max() + 1
        y_min, y_max = X_train2_scaled[:, 1].min() - 1, X_train2_scaled[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200)
        )
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        plt.figure(figsize=(6, 5))
        plt.contourf(xx, yy, Z, alpha=0.3)
        plt.scatter(
            X_train2_scaled[:, 0], X_train2_scaled[:, 1], c=y_train2, edgecolors="k"
        )
        plt.xlabel(feat1)
        plt.ylabel(feat2)
        plt.title("Decision Boundary")
        plot_url = plot_to_base64()
        plt.close()
        message = f"Decision Boundary using {feat1} & {feat2}"

    # 13–15. PCA + SVM
    elif step == "pca":
        pca = PCA(n_components=2)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)

        model = SVC(kernel="rbf", C=1, gamma="scale")
        model.fit(X_train_pca, y_train)
        result_confusion, result_classification, plot_url = evaluate_model(
            model, X_test_pca, y_test
        )

        # Decision boundary on PCA space
        x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
        y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200)
        )
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        plt.figure(figsize=(6, 5))
        plt.contourf(xx, yy, Z, alpha=0.3)
        plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, edgecolors="k")
        plt.xlabel("PCA1")
        plt.ylabel("PCA2")
        plt.title("PCA-SVM Decision Boundary")
        extra_plot_url = plot_to_base64()
        plt.close()
        message = "PCA-SVM Evaluation & Decision Boundary"

    return render_template(
        "svm.html",
        result_confusion=result_confusion,
        result_classification=result_classification,
        plot_url=plot_url,
        extra_plot_url=extra_plot_url,
        message=message,
    )
#-------decision tree ---------------------------
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# Convert TotalCharges to numeric and handle missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical variables
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if col != 'Churn':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# Encode target variable
if df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Features & target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Scale numeric features
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Decision Tree hyperparameters
decision_tree_params = [
    {'criterion':'gini', 'max_depth':3, 'min_samples_split':2},
    {'criterion':'entropy', 'max_depth':4, 'min_samples_split':4},
    {'criterion':'gini', 'max_depth':None, 'min_samples_split':2},
]

# Create directories for ROC images and Tree plots
os.makedirs('static/roc', exist_ok=True)
os.makedirs('static/trees', exist_ok=True)

@app.route("/decision_tree", methods=["GET","POST"])
def decision_tree():
    results = []

    # Decision Tree
    for i, params in enumerate(decision_tree_params):
        model = DecisionTreeClassifier(**params, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:,1]

        acc = round(accuracy_score(y_test, y_pred),4)
        prec = round(precision_score(y_test, y_pred),4)
        rec = round(recall_score(y_test, y_pred),4)
        f1 = round(f1_score(y_test, y_pred),4)
        roc_auc = round(roc_auc_score(y_test, y_prob),4)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc}")
        plt.plot([0,1],[0,1],'--',color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Decision Tree ROC Curve {i+1}')
        plt.legend()
        roc_path = f"static/roc/dt_{i+1}.png"
        plt.savefig(roc_path)
        plt.close()

        # Decision Tree Plot
        plt.figure(figsize=(20,10))
        plot_tree(model, feature_names=X.columns, class_names=['No','Yes'], filled=True, rounded=True)
        tree_path = f"static/trees/dt_{i+1}.png"
        plt.savefig(tree_path)
        plt.close()

        results.append({
            'model':'Decision Tree',
            'params': params,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'roc_curve': f"dt_{i+1}.png",
            'tree_plot': f"dt_{i+1}.png"
        })

    return render_template("decision_tree.html", results=results)

#-------------logistic regression----------------------------

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Handle TotalCharges (convert to numeric and drop NAs)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])

# Encode target variable
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Encode categorical variables
cat_cols = df.select_dtypes(include='object').drop('customerID', axis=1).columns
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Split features/target
X = df.drop(['customerID', 'Churn'], axis=1, errors='ignore')
y = df['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


@app.route("/logistic_regression", methods=["GET", "POST"])
def logistic_regression():
    acc, prec, rec, f1, cm_html, cr_html, roc_plot, roc_auc = [None] * 8

    if request.method == "POST":
        # Train Logistic Regression
        clf = LogisticRegression(solver='liblinear', C=1.0, penalty='l2', max_iter=200)
        clf.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = clf.predict(X_test_scaled)
        y_prob = clf.predict_proba(X_test_scaled)[:, 1]

        # Metrics
        acc = round(accuracy_score(y_test, y_pred), 4)
        prec = round(precision_score(y_test, y_pred), 4)
        rec = round(recall_score(y_test, y_pred), 4)
        f1 = round(f1_score(y_test, y_pred), 4)

        cm = confusion_matrix(y_test, y_pred)
        cm_html = pd.DataFrame(cm, columns=['Pred 0', 'Pred 1'],
                               index=['Actual 0', 'Actual 1']).to_html(classes="table table-bordered")

        cr_dict = classification_report(y_test, y_pred, output_dict=True)
        cr_html = pd.DataFrame(cr_dict).transpose().to_html(classes="table table-bordered")

        roc_auc = round(roc_auc_score(y_test, y_prob), 4)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        # ROC Curve Plot
        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc})')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        roc_plot = base64.b64encode(buf.getvalue()).decode()
        plt.close()

    return render_template(
        "logistic_regression.html",
        acc=acc, prec=prec, rec=rec, f1=f1,
        cm_html=cm_html, cr_html=cr_html,
        roc_auc=roc_auc, roc_plot=roc_plot
    )

#------------------random forest--------------------------
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# Convert TotalCharges to numeric and handle missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical variables
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if col != 'Churn':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# Encode target variable
if df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Features & target
X = df.drop('Churn', axis=1)
y = df['Churn']

# Scale numeric features
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Predefined Random Forest hyperparameters
rf_params_list = [
    {'n_estimators':50, 'max_depth':5, 'min_samples_split':2},
    {'n_estimators':100, 'max_depth':None, 'min_samples_split':2},
    {'n_estimators':150, 'max_depth':10, 'min_samples_split':5}
]

# Create directories for ROC images and tree plots
os.makedirs('static/roc', exist_ok=True)
os.makedirs('static/trees', exist_ok=True)

@app.route("/random_forest", methods=["GET","POST"])
def random_forest():
    results = []

    for i, params in enumerate(rf_params_list):
        model = RandomForestClassifier(**params, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:,1]

        acc = round(accuracy_score(y_test, y_pred),4)
        prec = round(precision_score(y_test, y_pred),4)
        rec = round(recall_score(y_test, y_pred),4)
        f1 = round(f1_score(y_test, y_pred),4)
        roc_auc = round(roc_auc_score(y_test, y_prob),4)
        cm = confusion_matrix(y_test, y_pred).tolist()

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc}")
        plt.plot([0,1],[0,1],'--',color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Random Forest ROC Curve {i+1}')
        plt.legend()
        roc_path = f"static/roc/rf_{i+1}.png"
        plt.savefig(roc_path)
        plt.close()

        # Plot single tree from the forest
        plt.figure(figsize=(20,10))
        plot_tree(model.estimators_[0], feature_names=X.columns, class_names=['No','Yes'], filled=True, rounded=True)
        tree_path = f"static/trees/rf_{i+1}.png"
        plt.savefig(tree_path)
        plt.close()

        results.append({
            'model':'Random Forest',
            'params': params,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'roc_curve': f"rf_{i+1}.png",
            'tree_plot': f"rf_{i+1}.png"
        })

    return render_template("random_forest.html", results=results)

#----------------polynomial regression-------------------------
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# Convert TotalCharges to numeric and handle missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical variables
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if col != 'Churn':
        df[col] = pd.Categorical(df[col]).codes

# Encode target variable as numeric (0/1)
if df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Select numeric features for polynomial regression
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
X = df[numeric_features]
y = df['Churn']

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Create directories for plots
os.makedirs('static/poly', exist_ok=True)

# Polynomial degrees to try
poly_degrees = [2, 3]

@app.route("/polynomial_regression", methods=["GET","POST"])
def polynomial_regression():
    results = []

    for i, degree in enumerate(poly_degrees):
        poly = PolynomialFeatures(degree=degree)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)

        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        y_pred = model.predict(X_test_poly)

        mse = round(mean_squared_error(y_test, y_pred),4)
        r2 = round(r2_score(y_test, y_pred),4)

        # Plot polynomial fit (using first feature 'tenure' vs predicted)
        plt.figure()
        plt.scatter(X_test[:,0], y_test, color='blue', label='Actual')
        plt.scatter(X_test[:,0], y_pred, color='red', label='Predicted')
        plt.xlabel('Tenure (scaled)')
        plt.ylabel('Churn')
        plt.title(f'Polynomial Regression Fit (degree={degree})')
        plt.legend()
        plot_path = f"static/poly/poly_{degree}.png"
        plt.savefig(plot_path)
        plt.close()

        results.append({
            'degree': degree,
            'mse': mse,
            'r2': r2,
            'plot': f"poly_{degree}.png"
        })

    return render_template("polynomial_regression.html", results=results)

#----------------linear regression------------------
# Drop irrelevant columns
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

# Convert TotalCharges to numeric and handle missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical variables
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if col != 'Churn':
        df[col] = pd.Categorical(df[col]).codes

# Encode target variable
if df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Numeric features
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
X = df[numeric_features]
y = df['Churn']

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Create directories for plots
os.makedirs('static/linear', exist_ok=True)

def run_linear_regression(X_train, X_test, y_train, y_test, single_feature_index=None):
    """Train linear regression and generate metrics + plots"""
    if single_feature_index is not None:
        X_train_model = X_train[:, [single_feature_index]]
        X_test_model = X_test[:, [single_feature_index]]
        feature_name = numeric_features[single_feature_index]
    else:
        X_train_model = X_train
        X_test_model = X_test
        feature_name = "Multi-Feature"

    model = LinearRegression()
    model.fit(X_train_model, y_train)
    y_pred = model.predict(X_test_model)

    mse = round(mean_squared_error(y_test, y_pred),4)
    r2 = round(r2_score(y_test, y_pred),4)

    # Actual vs Predicted plot
    plt.figure()
    plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual')
    plt.scatter(range(len(y_pred)), y_pred, color='red', label='Predicted')
    plt.xlabel('Index')
    plt.ylabel('Churn')
    plt.title(f'Actual vs Predicted ({feature_name})')
    plt.legend()
    plot_path1 = f'static/linear/actual_vs_pred_{feature_name}.png'
    plt.savefig(plot_path1)
    plt.close()

    # Residuals plot
    residuals = y_test - y_pred
    plt.figure()
    plt.scatter(y_pred, residuals, color='purple')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title(f'Residuals vs Predicted ({feature_name})')
    plot_path2 = f'static/linear/residuals_{feature_name}.png'
    plt.savefig(plot_path2)
    plt.close()

    # Prediction error histogram
    errors = np.abs(y_test - y_pred)
    plt.figure()
    plt.hist(errors, bins=30, color='orange', edgecolor='k')
    plt.xlabel('Absolute Error')
    plt.ylabel('Frequency')
    plt.title(f'Prediction Error Distribution ({feature_name})')
    plot_path3 = f'static/linear/error_{feature_name}.png'
    plt.savefig(plot_path3)
    plt.close()

    return {
        'feature': feature_name,
        'mse': mse,
        'r2': r2,
        'actual_vs_pred': f'actual_vs_pred_{feature_name}.png',
        'residuals': f'residuals_{feature_name}.png',
        'error_dist': f'error_{feature_name}.png'
    }

@app.route("/linear_regression", methods=["GET","POST"])
def linear_regression():
    results = []

    # Single feature regressions
    for i in range(len(numeric_features)):
        res = run_linear_regression(X_train, X_test, y_train, y_test, single_feature_index=i)
        results.append(res)

    # Multi-linear regression
    res_multi = run_linear_regression(X_train, X_test, y_train, y_test)
    results.append(res_multi)

    return render_template("linear_regression.html", results=results)

#-------------XGBOOST-----------------
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if col != 'Churn':
        df[col] = pd.Categorical(df[col]).codes

if df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Features & target
numeric_features = ['tenure','MonthlyCharges','TotalCharges']
X = df[numeric_features]
y = df['Churn']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Create directories for plots
os.makedirs("static/xgb", exist_ok=True)

# --------------------------
# XGBoost evaluation function
# --------------------------
def evaluate_xgboost(X_tr, y_tr, X_te, y_te, title="XGBoost", use_dmatrix=False, smoteenn=False):
    results = {}
    if smoteenn:
        smenn = SMOTEENN(random_state=42)
        X_tr, y_tr = smenn.fit_resample(X_tr, y_tr)
        dtrain = DMatrix(X_tr, label=y_tr)
        dtest = DMatrix(X_te, label=y_te)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": 42
        }
        evals = [(dtest, "eval")]
        bst = xgb_train(params, dtrain, num_boost_round=500, evals=evals, early_stopping_rounds=30, verbose_eval=False)
        y_proba = bst.predict(dtest)
        thresholds = np.arange(0.3,0.7,0.01)
        f1_scores = []
        for t in thresholds:
            y_pred_t = (y_proba >= t).astype(int)
            f1_scores.append(f1_score(y_te, y_pred_t))
        best_thresh = thresholds[np.argmax(f1_scores)]
        y_pred = (y_proba >= best_thresh).astype(int)
        results['threshold'] = round(best_thresh,2)
    else:
        if title=="XGBoost + SMOTE":
            sm = SMOTE(random_state=42)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
            scale_pos_weight=1
        else:
            scale_pos_weight = sum(y_tr==0)/sum(y_tr==1)
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            use_label_encoder=False,
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:,1]

    # Metrics
    results.update({
        'title': title,
        'accuracy': round(accuracy_score(y_te, y_pred),4),
        'precision': round(precision_score(y_te, y_pred),4),
        'recall': round(recall_score(y_te, y_pred),4),
        'f1': round(f1_score(y_te, y_pred),4),
        'roc_auc': round(roc_auc_score(y_te, y_proba),4),
        'confusion_matrix': confusion_matrix(y_te, y_pred).tolist()
    })

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_te, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC AUC={results["roc_auc"]}')
    plt.plot([0,1],[0,1],'--',color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title} ROC Curve')
    plt.legend()
    roc_path = f'static/xgb/{title.replace(" ","_")}_roc.png'
    plt.savefig(roc_path)
    plt.close()
    results['roc_curve'] = f'{title.replace(" ","_")}_roc.png'

    return results

# --------------------------
# Flask route
# --------------------------
@app.route("/xgboost",methods=["GET","POST"])
def xgboost():
    results = []
    # Plain XGBoost
    results.append(evaluate_xgboost(X_train, y_train, X_test, y_test, title="XGBoost"))

    # XGBoost + SMOTE
    results.append(evaluate_xgboost(X_train, y_train, X_test, y_test, title="XGBoost + SMOTE"))

    # XGBoost + SMOTEENN
    results.append(evaluate_xgboost(X_train, y_train, X_test, y_test, title="XGBoost + SMOTEENN", smoteenn=True))

    return render_template("xgboost.html", results=results)

#-------------gradient boost----------------
if 'customerID' in df.columns:
    df.drop('customerID', axis=1, inplace=True)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    if col != 'Churn':
        df[col] = pd.Categorical(df[col]).codes

if df['Churn'].dtype == 'object':
    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Features & target
numeric_features = ['tenure','MonthlyCharges','TotalCharges']
X = df[numeric_features]
y = df['Churn']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Create directories for plots
os.makedirs("static/gb", exist_ok=True)

# --------------------------
# Gradient Boosting evaluation function
# --------------------------
def evaluate_gb(X_tr, y_tr, X_te, y_te, title="GradientBoosting", smoteenn=False):
    results = {}
    
    # Apply SMOTEENN if requested
    if smoteenn:
        smenn = SMOTEENN(random_state=42)
        X_tr, y_tr = smenn.fit_resample(X_tr, y_tr)
    
    # Apply SMOTE for "GradientBoosting + SMOTE"
    elif title=="GradientBoosting + SMOTE":
        sm = SMOTE(random_state=42)
        X_tr, y_tr = sm.fit_resample(X_tr, y_tr)

    # Train model
    model = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        random_state=42
    )
    model.fit(X_tr, y_tr)
    
    # Predictions
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:,1]

    # Metrics
    results.update({
        'title': title,
        'accuracy': round(accuracy_score(y_te, y_pred),4),
        'precision': round(precision_score(y_te, y_pred),4),
        'recall': round(recall_score(y_te, y_pred),4),
        'f1': round(f1_score(y_te, y_pred),4),
        'roc_auc': round(roc_auc_score(y_te, y_proba),4),
        'confusion_matrix': confusion_matrix(y_te, y_pred).tolist()
    })

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_te, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC AUC={results["roc_auc"]}')
    plt.plot([0,1],[0,1],'--',color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{title} ROC Curve')
    plt.legend()
    roc_path = f'static/gb/{title.replace(" ","_")}_roc.png'
    plt.savefig(roc_path)
    plt.close()
    results['roc_curve'] = f'{title.replace(" ","_")}_roc.png'

    return results

# --------------------------
# Flask route
# --------------------------
@app.route("/gradient_boosting", methods=["GET","POST"])
def gradient_boosting():
    results = []
    # Plain Gradient Boosting
    results.append(evaluate_gb(X_train, y_train, X_test, y_test, title="GradientBoosting"))
    # Gradient Boosting + SMOTE
    results.append(evaluate_gb(X_train, y_train, X_test, y_test, title="GradientBoosting + SMOTE"))
    # Gradient Boosting + SMOTEENN
    results.append(evaluate_gb(X_train, y_train, X_test, y_test, title="GradientBoosting + SMOTEENN", smoteenn=True))
    
    return render_template("gradient_boosting.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)