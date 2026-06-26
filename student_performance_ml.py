# -*- coding: utf-8 -*-
"""
Student Performance Indicator - Machine Learning Project Lifecycle
==================================================================

This script demonstrates the complete lifecycle of a Machine Learning Project:
1. Understanding the Problem Statement
2. Data Collection
3. Data Checks to Perform
4. Exploratory Data Analysis (EDA)
5. Data Pre-Processing
6. Model Training
7. Model Evaluation and Choosing the Best Model

Author: AI Assistant
Date: June 2026
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Models to evaluate
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neighbors import KNeighborsRegressor

# Set styling for plots
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def print_header(title):
    print("\n" + "="*80)
    print(f" {title.upper()} ".center(80, "="))
    print("="*80)

# ==============================================================================
# 1. UNDERSTANDING THE PROBLEM STATEMENT
# ==============================================================================
print_header("1. Understanding the Problem Statement")
print("""
Problem Statement:
This project understands how the student's performance (test scores) is affected by 
other variables such as Gender, Ethnicity, Parental Level of Education, Lunch, and 
Test Preparation Course.

Our goal is to build a Machine Learning regression model to predict the "math score" 
using the demographic features and the other test scores (reading score, writing score).
""")

# ==============================================================================
# 2. DATA COLLECTION
# ==============================================================================
print_header("2. Data Collection")
csv_path = "student_performance.csv"

if not os.path.exists(csv_path):
    print(f"Error: {csv_path} not found! Please ensure it is present in the current working directory.")
    # Fallback/Dummy data creation for safety
    df = pd.DataFrame({
        'gender': ['female', 'male', 'female', 'male'],
        'race/ethnicity': ['group B', 'group C', 'group B', 'group A'],
        'parental level of education': ["bachelor's degree", 'some college', "master's degree", "associate's degree"],
        'lunch': ['standard', 'standard', 'standard', 'free/reduced'],
        'test preparation course': ['none', 'completed', 'none', 'none'],
        'math score': [72, 69, 90, 47],
        'reading score': [72, 90, 95, 57],
        'writing score': [74, 88, 93, 44]
    })
    df.to_csv(csv_path, index=False)
    print("Created a fallback dataset.")
else:
    df = pd.read_csv(csv_path)
    print(f"Dataset successfully loaded from '{csv_path}'. Shape: {df.shape[0]} rows, {df.shape[1]} columns.")

print("\nFirst 5 rows of the dataset:")
print(df.head())

# ==============================================================================
# 3. DATA CHECKS TO PERFORM
# ==============================================================================
print_header("3. Data Checks to Perform")

print("Checking Missing values:")
missing_values = df.isnull().sum()
print(missing_values)
print(f"Total missing values: {missing_values.sum()}")

print("\nChecking Duplicates:")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")

print("\nChecking Data Types:")
print(df.dtypes)

print("\nChecking Number of Unique Values per Column:")
for col in df.columns:
    print(f" - {col}: {df[col].nunique()} unique values")

print("\nChecking Descriptive Statistics of Numerical Features:")
print(df.describe())

print("\nExploring Unique Values of Categorical Variables:")
categorical_cols = df.select_dtypes(include='object').columns.tolist()
for col in categorical_cols:
    print(f"Categories in '{col}':", df[col].unique().tolist())

# Add Average Score and Total Score features for analysis
df['total_score'] = df['math score'] + df['reading score'] + df['writing score']
df['average_score'] = df['total_score'] / 3

# ==============================================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
print_header("4. Exploratory Data Analysis (EDA)")
print("Generating and printing key summary statistics from EDA...")

# 4.1 Check overall score distributions
print("\nOverall Scores Analysis:")
print(df[['math score', 'reading score', 'writing score', 'average_score']].mean())

# 4.2 Impact of gender on scores
print("\nMean Scores grouped by Gender:")
print(df.groupby('gender')[['math score', 'reading score', 'writing score', 'average_score']].mean())

# 4.3 Impact of Parental Education on average score
print("\nMean Average Score grouped by Parental Education Level:")
print(df.groupby('parental level of education')['average_score'].mean().sort_values(ascending=False))

# 4.4 Impact of Lunch type on average score
print("\nMean Average Score grouped by Lunch Type:")
print(df.groupby('lunch')['average_score'].mean())

# 4.5 Impact of Test Prep course on scores
print("\nMean scores grouped by Test Preparation Course:")
print(df.groupby('test preparation course')[['math score', 'reading score', 'writing score', 'average_score']].mean())

# Save EDA figures to check visual trends
print("\nSaving EDA visual analysis plots...")
os.makedirs("eda_plots", exist_ok=True)

# Plot 1: Scores distribution
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
sns.histplot(df['math score'], kde=True, color='blue')
plt.title('Math Score Distribution')
plt.subplot(1, 3, 2)
sns.histplot(df['reading score'], kde=True, color='green')
plt.title('Reading Score Distribution')
plt.subplot(1, 3, 3)
sns.histplot(df['writing score'], kde=True, color='orange')
plt.title('Writing Score Distribution')
plt.tight_layout()
plt.savefig('eda_plots/score_distributions.png')
plt.close()

# Plot 2: Math score vs other scores
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x='reading score', y='math score', hue='gender', data=df)
plt.title('Reading Score vs Math Score')
plt.subplot(1, 2, 2)
sns.scatterplot(x='writing score', y='math score', hue='gender', data=df)
plt.title('Writing Score vs Math Score')
plt.tight_layout()
plt.savefig('eda_plots/math_vs_others.png')
plt.close()

# Plot 3: Lunch and Test prep impact
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.boxplot(x='lunch', y='math score', data=df)
plt.title('Lunch Type vs Math Score')
plt.subplot(1, 2, 2)
sns.boxplot(x='test preparation course', y='math score', data=df)
plt.title('Test Prep Course vs Math Score')
plt.tight_layout()
plt.savefig('eda_plots/categorical_impacts.png')
plt.close()

print("EDA visual plots saved in 'eda_plots/' directory.")

# ==============================================================================
# 5. DATA PRE-PROCESSING
# ==============================================================================
print_header("5. Data Pre-Processing")

# Target is 'math score'. Drop the synthesized 'total_score' and 'average_score' columns
X = df.drop(columns=['math score', 'total_score', 'average_score'], axis=1)
y = df['math score']

print(f"Features shape (X): {X.shape}")
print(f"Target shape (y): {y.shape}")

# Identify numeric and categorical columns
num_features = X.select_dtypes(exclude="object").columns.tolist()
cat_features = X.select_dtypes(include="object").columns.tolist()

print(f"Numerical Features: {num_features}")
print(f"Categorical Features: {cat_features}")

# Create Preprocessing Pipeline
num_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('one_hot_encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num_pipeline', num_pipeline, num_features),
    ('cat_pipeline', cat_pipeline, cat_features)
])

# Fit and Transform Features
X_processed = preprocessor.fit_transform(X)
print(f"Processed features dimensions: {X_processed.shape}")

# Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
print(f"Training set size: X={X_train.shape}, y={y_train.shape}")
print(f"Testing set size: X={X_test.shape}, y={y_test.shape}")

# ==============================================================================
# 6. MODEL TRAINING & 7. CHOOSE BEST MODEL
# ==============================================================================
print_header("6. Model Training & 7. Choosing the Best Model")

# Define a dictionary of models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "ElasticNet": ElasticNet(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "K-Neighbors Regressor": KNeighborsRegressor()
}

# Training and evaluating each model
model_list = []
r2_list = []
mae_list = []
rmse_list = []

print(f"{'Model Name':<25} | {'R2 Score':<10} | {'MAE':<10} | {'RMSE':<10}")
print("-" * 65)

for model_name, model in models.items():
    # Fit the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate evaluation metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Store results
    model_list.append(model_name)
    r2_list.append(r2)
    mae_list.append(mae)
    rmse_list.append(rmse)
    
    print(f"{model_name:<25} | {r2:10.4f} | {mae:10.4f} | {rmse:10.4f}")

# Compile into a metrics DataFrame
results_df = pd.DataFrame({
    'Model': model_list,
    'R2_Score': r2_list,
    'MAE': mae_list,
    'RMSE': rmse_list
}).sort_values(by='R2_Score', ascending=False).reset_index(drop=True)

print("\nSorted Model Leaderboard (by R2 Score):")
print(results_df)

# Choose best model
best_model_info = results_df.iloc[0]
best_model_name = best_model_info['Model']
best_model_r2 = best_model_info['R2_Score']

print("\n" + "*"*80)
print(f" BEST MODEL IDENTIFIED: {best_model_name.upper()} ".center(80, "*"))
print(f"R2 Score on Test Set: {best_model_r2:.4f}".center(80))
print(f"Mean Absolute Error (MAE): {best_model_info['MAE']:.4f}".center(80))
print(f"Root Mean Squared Error (RMSE): {best_model_info['RMSE']:.4f}".center(80))
print("*"*80)

# Save the metrics to a CSV for external reference
results_df.to_csv("model_leaderboard.csv", index=False)
print("\nSaved leaderboard results to 'model_leaderboard.csv'.")
print("Machine learning project lifecycle pipeline run completed successfully!")
