# ==========================================================
# CUSTOMER CHURN PREDICTION USING MACHINE LEARNING
# IBM Telco Customer Churn Dataset
# ==========================================================

# -----------------------------
# Import Libraries
# -----------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("="*70)
print("FIRST FIVE ROWS")
print("="*70)

print(df.head())

print("\n")

print("="*70)
print("DATASET SHAPE")
print("="*70)

print(df.shape)

print("\n")

print("="*70)
print("DATASET INFORMATION")
print("="*70)

print(df.info())

print("\n")

print("="*70)
print("MISSING VALUES")
print("="*70)

print(df.isnull().sum())

# -----------------------------
# Data Cleaning
# -----------------------------

# Remove customer ID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing values

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Remove duplicates

print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("\nDataset Shape After Cleaning :")
print(df.shape)

# -----------------------------
# Exploratory Data Analysis
# -----------------------------

# Churn Distribution

plt.figure(figsize=(6,5))

df["Churn"].value_counts().plot(
    kind="bar"
)

plt.title("Customer Churn")
plt.xlabel("Churn")
plt.ylabel("Customers")
plt.grid(axis="y")

plt.show()

# Gender Distribution

plt.figure(figsize=(6,5))

df["gender"].value_counts().plot(
    kind="bar"
)

plt.title("Gender Distribution")
plt.grid(axis="y")

plt.show()

# Contract Distribution

plt.figure(figsize=(7,5))

df["Contract"].value_counts().plot(
    kind="bar"
)

plt.title("Contract Type")
plt.grid(axis="y")

plt.show()

# Internet Service

plt.figure(figsize=(7,5))

df["InternetService"].value_counts().plot(
    kind="bar"
)

plt.title("Internet Service")
plt.grid(axis="y")

plt.show()

# Monthly Charges

plt.figure(figsize=(7,5))

plt.hist(
    df["MonthlyCharges"],
    bins=30
)

plt.title("Monthly Charges")
plt.xlabel("Charges")
plt.ylabel("Frequency")

plt.show()

# Tenure

plt.figure(figsize=(7,5))

plt.hist(
    df["tenure"],
    bins=30
)

plt.title("Customer Tenure")
plt.xlabel("Months")
plt.ylabel("Customers")

plt.show()

print("\nEDA Completed Successfully")

# ==========================================================
# PART 2
# Data Preprocessing
# ==========================================================

print("\n" + "="*70)
print("DATA PREPROCESSING")
print("="*70)

# -----------------------------
# Encode Target Column
# -----------------------------

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# -----------------------------
# One-Hot Encoding
# -----------------------------

df = pd.get_dummies(
    df,
    drop_first=True,
    dtype=int
)

print("\nDataset after Encoding")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nChecking Data Types")

print(df.dtypes)

# Verify no string columns remain

string_columns = df.select_dtypes(
    include=["object", "string"]
).columns

print("\nString Columns Remaining :")

print(string_columns)

# -----------------------------
# Features and Target
# -----------------------------

X = df.drop("Churn", axis=1)

y = df["Churn"]

print("\nFeature Matrix Shape :", X.shape)
print("Target Shape :", y.shape)

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# -----------------------------
# Feature Scaling
# -----------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed")

print("\nTraining Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ==========================================================
# PART 3
# Model Training & Evaluation
# ==========================================================

print("\n" + "=" * 70)
print("MODEL TRAINING")
print("=" * 70)

# ==========================================================
# Logistic Regression
# ==========================================================

print("\nTraining Logistic Regression...")

lr_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, lr_pred)

print("\nLogistic Regression Completed!")

print(f"Accuracy : {lr_accuracy:.4f}")

print("\nConfusion Matrix")

print(confusion_matrix(y_test, lr_pred))

print("\nClassification Report")

print(classification_report(y_test, lr_pred))

# ==========================================================
# Decision Tree
# ==========================================================

print("\n" + "=" * 70)

print("Training Decision Tree...")

dt_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDecision Tree Completed!")

print(f"Accuracy : {dt_accuracy:.4f}")

print("\nConfusion Matrix")

print(confusion_matrix(y_test, dt_pred))

print("\nClassification Report")

print(classification_report(y_test, dt_pred))

# ==========================================================
# Random Forest
# ==========================================================

print("\n" + "=" * 70)

print("Training Random Forest...")

rf_model = RandomForestClassifier(

    n_estimators=200,

    random_state=42,

    max_depth=10
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Completed!")

print(f"Accuracy : {rf_accuracy:.4f}")

print("\nConfusion Matrix")

print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report")

print(classification_report(y_test, rf_pred))

# ==========================================================
# Compare Models
# ==========================================================

comparison = pd.DataFrame({

    "Model": [

        "Logistic Regression",

        "Decision Tree",

        "Random Forest"

    ],

    "Accuracy": [

        lr_accuracy,

        dt_accuracy,

        rf_accuracy

    ]

})

comparison["Accuracy"] = comparison["Accuracy"] * 100

comparison = comparison.sort_values(

    by="Accuracy",

    ascending=False

)

print("\n" + "=" * 70)

print("MODEL COMPARISON")

print("=" * 70)

print(comparison)

best_model = comparison.iloc[0]

print("\nBest Model")

print(best_model["Model"])

print(f"Accuracy : {best_model['Accuracy']:.2f}%")

# ==========================================================
# PART 4
# Feature Importance, Save Model & Prediction
# ==========================================================

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

# Since X_train was scaled into a NumPy array,
# use the original column names from X
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

# -----------------------------
# Top 10 Important Features
# -----------------------------

plt.figure(figsize=(10,6))

top10 = feature_importance.head(10)

plt.barh(
    top10["Feature"],
    top10["Importance"]
)

plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.show()

# ==========================================================
# Confusion Matrix Graphs
# ==========================================================

print("\nDisplaying Confusion Matrices...")

ConfusionMatrixDisplay.from_estimator(
    lr_model,
    X_test,
    y_test
)

plt.title("Logistic Regression")

plt.show()

ConfusionMatrixDisplay.from_estimator(
    dt_model,
    X_test,
    y_test
)

plt.title("Decision Tree")

plt.show()

ConfusionMatrixDisplay.from_estimator(
    rf_model,
    X_test,
    y_test
)

plt.title("Random Forest")

plt.show()

# ==========================================================
# Save Model
# ==========================================================

joblib.dump(rf_model, "churn_model.pkl")

print("\nModel saved as 'churn_model.pkl'")

# Save scaler as well
joblib.dump(scaler, "scaler.pkl")

print("Scaler saved as 'scaler.pkl'")

# ==========================================================
# Load Model
# ==========================================================

loaded_model = joblib.load("churn_model.pkl")

loaded_scaler = joblib.load("scaler.pkl")

print("\nSaved model loaded successfully!")

# ==========================================================
# Predict on Sample Customer
# ==========================================================

sample_customer = X.iloc[[0]]

sample_customer_scaled = loaded_scaler.transform(sample_customer)

prediction = loaded_model.predict(sample_customer_scaled)

probability = loaded_model.predict_proba(sample_customer_scaled)

print("\n" + "=" * 70)
print("PREDICTION")
print("=" * 70)

actual = y.iloc[0]

print("Actual Value      :", "Churn" if actual == 1 else "No Churn")

print("Predicted Value   :", "Churn" if prediction[0] == 1 else "No Churn")

print()

print("Probability of NOT Churning : {:.2f}%".format(probability[0][0] * 100))

print("Probability of Churning     : {:.2f}%".format(probability[0][1] * 100))


print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)

print("Dataset Shape :", df.shape)

print("Training Samples :", len(X_train))

print("Testing Samples :", len(X_test))

print()

print(comparison)

print()

print("Best Model :", best_model["Model"])

print("Best Accuracy : {:.2f}%".format(best_model["Accuracy"]))

print("\nProject Completed Successfully!")