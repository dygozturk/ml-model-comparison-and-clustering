#!/usr/bin/env python
# coding: utf-8

# In[16]:


import pandas as pd
import numpy as np

# Load the dataset
weather_data = pd.read_csv('C:\\Users\\Lenovo\\Desktop\\Data Ming Homework\\weatherAUS.csv')

# Preview the first few rows of the dataset
print(weather_data.head())

# Check for missing values in the dataset
print(weather_data.isnull().sum())

# Calculate the percentage of missing values
missing_percentage = weather_data.isnull().sum() / len(weather_data) * 100
print("Percentage of missing values (%):")
print(missing_percentage)


# In[26]:


# Fill missing values in numeric columns with the median value of each column
numeric_cols = ['MinTemp', 'MaxTemp', 'Rainfall', 'Humidity9am', 'Pressure9am']
for col in numeric_cols:
    weather_data[col].fillna(weather_data[col].median(), inplace=True)

# Fill missing values in categorical columns with the most frequent (mode) value of each column
categorical_cols = ['WindGustDir', 'WindDir9am', 'WindDir3pm']
for col in categorical_cols:
    weather_data[col].fillna(weather_data[col].mode()[0], inplace=True)

# Drop columns with a very high percentage of missing values
weather_data.drop(['Evaporation', 'Sunshine', 'Cloud9am', 'Cloud3pm'], axis=1, inplace=True, errors='ignore')

# Check for missing values again after the above operations
print("Post missing value check:")
print(weather_data.isnull().sum())


# In[27]:


# X: Features used by the model for learning (independent variables)
# y: Target variable to be predicted (dependent variable)
X = weather_data[['MinTemp', 'Rainfall', 'Humidity9am', 'Pressure9am']]
y = weather_data['MaxTemp']

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[4]:


from sklearn.preprocessing import StandardScaler

# Özellikleri ölçeklendir
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[28]:


from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Linear regression model
linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)

# Make predictions and evaluate performance
y_pred = linear_model.predict(X_test_scaled)

# Print performance metrics
print(f"Linear Regression MSE: {mean_squared_error(y_test, y_pred)}")
print(f"Linear Regression MAE: {mean_absolute_error(y_test, y_pred)}")
print(f"Linear Regression R^2 Score: {r2_score(y_test, y_pred)}")


# In[31]:


from sklearn.linear_model import Ridge

# Ridge regression model
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_scaled, y_train)

# Make predictions and evaluate performance
ridge_y_pred = ridge_model.predict(X_test_scaled)

# Print performance metrics
print(f"Ridge Regression MSE: {mean_squared_error(y_test, ridge_y_pred)}")
print(f"Ridge Regression R^2 Score: {r2_score(y_test, ridge_y_pred)}")


# In[32]:


from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Lasso regression model
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train_scaled, y_train)

# Make predictions and evaluate performance
lasso_y_pred = lasso_model.predict(X_test_scaled)

# Print performance metrics
print(f"Lasso Regression MSE: {mean_squared_error(y_test, lasso_y_pred)}")
print(f"Lasso Regression MAE: {mean_absolute_error(y_test, lasso_y_pred)}")
print(f"Lasso Regression R^2 Score: {r2_score(y_test, lasso_y_pred)}")


# In[33]:


from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Random Forest regression model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Make predictions and evaluate performance
rf_y_pred = rf_model.predict(X_test)

# Print performance metrics
print(f"Random Forest Regression MSE: {mean_squared_error(y_test, rf_y_pred)}")
print(f"Random Forest Regression MAE: {mean_absolute_error(y_test, rf_y_pred)}")
print(f"Random Forest Regression R^2 Score: {r2_score(y_test, rf_y_pred)}")


# In[34]:


import matplotlib.pyplot as plt

# Create a scatter plot to compare actual and predicted values
plt.scatter(y_test, y_pred, alpha=0.5)

# Label the x-axis as "Actual Values"
plt.xlabel("Actual Values")

# Label the y-axis as "Predicted Values"
plt.ylabel("Predicted Values")

# Add a title to the plot
plt.title("Linear Regression - Actual vs Predicted")

# Display the plot
plt.show()


# In[36]:


models = ['Linear', 'Ridge', 'Lasso', 'Random Forest']

# Calculate Mean Squared Error (MSE) for each model
mse_scores = [
    mean_squared_error(y_test, y_pred),  # MSE for Linear Regression
    mean_squared_error(y_test, ridge_y_pred),  # MSE for Ridge Regression
    mean_squared_error(y_test, lasso_y_pred),  # MSE for Lasso Regression
    mean_squared_error(y_test, rf_y_pred),  # MSE for Random Forest Regression
]

# Create a bar chart to compare MSE of different models
plt.bar(models, mse_scores, alpha=0.7)

# Add a title to the chart
plt.title("Model Performance Comparison (MSE)")

# Label the y-axis as "Mean Squared Error"
plt.ylabel("Mean Squared Error")

# Display the chart
plt.show()


# In[35]:


mae_scores = [
    mean_absolute_error(y_test, y_pred),  # MAE for Linear Regression
    mean_absolute_error(y_test, ridge_y_pred),  # MAE for Ridge Regression
    mean_absolute_error(y_test, lasso_y_pred),  # MAE for Lasso Regression
    mean_absolute_error(y_test, rf_y_pred),  # MAE for Random Forest Regression
]

# Create a bar chart to compare Mean Absolute Error (MAE) of different models
plt.bar(models, mae_scores, alpha=0.7, color='orange')

# Add a title to the chart
plt.title("Model Performance Comparison (MAE)")

# Label the y-axis as "Mean Absolute Error"
plt.ylabel("Mean Absolute Error")

# Display the chart
plt.show()


# In[37]:


r2_scores = [
    r2_score(y_test, y_pred),  # R² Score for Linear Regression
    r2_score(y_test, ridge_y_pred),  # R² Score for Ridge Regression
    r2_score(y_test, lasso_y_pred),  # R² Score for Lasso Regression
    r2_score(y_test, rf_y_pred),  # R² Score for Random Forest Regression
]

# Create a bar chart to compare R² scores of different models
plt.bar(models, r2_scores, alpha=0.7, color='green')

# Add a title to the chart
plt.title("Model Performance Comparison (R² Score)")

# Label the y-axis as "R² Score"
plt.ylabel("R² Score")

# Limit the y-axis to values between 0 and 1, as R² scores range between these values
plt.ylim(0, 1)

# Display the chart
plt.show()


# In[ ]:




