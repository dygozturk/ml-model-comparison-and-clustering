#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import the required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Load the dataset (File name: WineQT.csv)
file_path = 'data\WineQT.csv' 
wine_data = pd.read_csv(file_path)

# Display the first few rows
wine_data.head()


# In[2]:


# Get information about the dataset
wine_data.info()

# Check for missing values
wine_data.isnull().sum()


# In[3]:


# Convert the target variable to binary (quality > 5: 1, others: 0)
wine_data['quality'] = (wine_data['quality'] > 5).astype(int)

# Remove the 'Id' column
wine_data_cleaned = wine_data.drop(columns=['Id'])

# Check the distribution of the target variable
wine_data_cleaned['quality'].value_counts()


# In[4]:


# Split features (X) and target variable (y)
X = wine_data_cleaned.drop(columns=['quality'])
y = wine_data_cleaned['quality']

# Split into training (70%), validation (15%), and test (15%) sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# In[5]:


# Decision Tree Model
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, y_train)

# Make predictions on the validation set
y_val_pred = dt_model.predict(X_val_scaled)

# Performance metrics
dt_accuracy = accuracy_score(y_val, y_val_pred)
dt_precision = precision_score(y_val, y_val_pred)
dt_recall = recall_score(y_val, y_val_pred)
dt_f1 = f1_score(y_val, y_val_pred)

# Confusion Matrix
dt_confusion = confusion_matrix(y_val, y_val_pred)

# Print the results
print("Decision Tree Metrics:")
print(f"Accuracy: {dt_accuracy:.2f}")
print(f"Precision: {dt_precision:.2f}")
print(f"Recall: {dt_recall:.2f}")
print(f"F1 Score: {dt_f1:.2f}")
print("\nConfusion Matrix:")
print(dt_confusion)


# In[6]:


# Evaluate Decision Tree on the test set
y_test_pred = dt_model.predict(X_test_scaled)

# Calculate metrics
test_accuracy_dt = accuracy_score(y_test, y_test_pred)
test_precision_dt = precision_score(y_test, y_test_pred)
test_recall_dt = recall_score(y_test, y_test_pred)
test_f1_dt = f1_score(y_test, y_test_pred)

# Print the results
print("Decision Tree Test Set Metrics:")
print(f"Accuracy: {test_accuracy_dt:.2f}")
print(f"Precision: {test_precision_dt:.2f}")
print(f"Recall: {test_recall_dt:.2f}")
print(f"F1 Score: {test_f1_dt:.2f}")


# In[7]:


# Decision Tree Model
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Visualization of the Decision Tree
plt.figure(figsize=(20, 10))  # Adjust the size of the visualization
plot_tree(dt_model, 
          feature_names=X.columns,  # Octet the names of the properties used
          class_names=['Low Quality', 'High Quality'],  # Octet the names of the classes
          filled=True)  # Colors the nodes according to the information gain
plt.title("Decision Tree Visualization")
plt.show()


# In[8]:


# Random Forest Modeli
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Make predictions on the validation set
y_val_pred_rf = rf_model.predict(X_val_scaled)

# Performance metrics
rf_accuracy = accuracy_score(y_val, y_val_pred_rf)
rf_precision = precision_score(y_val, y_val_pred_rf)
rf_recall = recall_score(y_val, y_val_pred_rf)
rf_f1 = f1_score(y_val, y_val_pred_rf)

# Confusion Matrix
rf_confusion = confusion_matrix(y_val, y_val_pred_rf)

# Print the results
print("Random Forest Metrics:")
print(f"Accuracy: {rf_accuracy:.2f}")
print(f"Precision: {rf_precision:.2f}")
print(f"Recall: {rf_recall:.2f}")
print(f"F1 Score: {rf_f1:.2f}")
print("\nConfusion Matrix:")
print(rf_confusion)


# In[9]:


# Evaluate on test set for Random Forest
y_test_pred_rf = rf_model.predict(X_test_scaled)
test_accuracy_rf = accuracy_score(y_test, y_test_pred_rf)
test_precision_rf = precision_score(y_test, y_test_pred_rf)
test_recall_rf = recall_score(y_test, y_test_pred_rf)
test_f1_rf = f1_score(y_test, y_test_pred_rf)

# Print the results
print("Random Forest Test Set Metrics:")
print(f"Accuracy: {test_accuracy_rf:.2f}")
print(f"Precision: {test_precision_rf:.2f}")
print(f"Recall: {test_recall_rf:.2f}")
print(f"F1 Score: {test_f1_rf:.2f}")


# In[10]:


# Random Forest Model
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Select the first tree in the Random Forest and visualize it
plt.figure(figsize=(20, 10))
plot_tree(rf_model.estimators_[0],  # We choose the first tree
          feature_names=X.columns,  # Octet the names of the properties used
          class_names=['Low Quality', 'High Quality'],  # Octet the names of the classes
          filled=True)  # Colors the nodes according to the information gain
plt.title("Random Forest - First Tree Visualization")
plt.show()


# In[11]:


# Comparison of Decision Tree and Random Forest
print("Comparison of Models:")
print("Model          | Accuracy | Precision | Recall | F1 Score")
print(f"Decision Tree  | {dt_accuracy:.2f}   | {dt_precision:.2f}   | {dt_recall:.2f}  | {dt_f1:.2f}")
print(f"Random Forest  | {rf_accuracy:.2f}   | {rf_precision:.2f}   | {rf_recall:.2f}  | {rf_f1:.2f}")


# In[12]:


import matplotlib.pyplot as plt
import seaborn as sns

# Visualization of the Confusion Matrix
def plot_confusion_matrix(confusion, title):
    plt.figure(figsize=(6, 6))
    sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', xticklabels=['Low Quality', 'High Quality'], yticklabels=['Low Quality', 'High Quality'])
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

# Decision Tree
plot_confusion_matrix(dt_confusion, "Decision Tree Confusion Matrix")

# Random Forest
plot_confusion_matrix(rf_confusion, "Random Forest Confusion Matrix")


# In[13]:


import matplotlib.pyplot as plt
import numpy as np

# Model names and metrics
models = ['Decision Tree', 'Random Forest']
accuracy = [dt_accuracy, rf_accuracy]
precision = [dt_precision, rf_precision]
recall = [dt_recall, rf_recall]
f1_score = [dt_f1, rf_f1]

# Bar width and indices
bar_width = 0.2
indices = np.arange(len(models))

# Draw the bar chart
plt.figure(figsize=(10, 6))
plt.bar(indices, accuracy, bar_width, label='Accuracy')
plt.bar(indices + bar_width, precision, bar_width, label='Precision')
plt.bar(indices + 2 * bar_width, recall, bar_width, label='Recall')
plt.bar(indices + 3 * bar_width, f1_score, bar_width, label='F1 Score')

# Chart formatting
plt.xlabel('Models', fontsize=12)
plt.ylabel('Scores', fontsize=12)
plt.title('Comparison of Decision Tree and Random Forest Metrics', fontsize=14)
plt.xticks(indices + bar_width * 1.5, models)
plt.legend()

# Show the chart
plt.tight_layout()
plt.show()


# In[14]:


import matplotlib.pyplot as plt
import numpy as np

# Model names and metrics
models = ['Decision Tree', 'Random Forest']
test_accuracy = [test_accuracy_dt, test_accuracy_rf]
test_precision = [test_precision_dt, test_precision_rf]
test_recall = [test_recall_dt, test_recall_rf]
test_f1_score = [test_f1_dt, test_f1_rf]

# Bar width and indices
bar_width = 0.2
indices = np.arange(len(models))

# Draw the bar chart
plt.figure(figsize=(10, 6))
plt.bar(indices, test_accuracy, bar_width, label='Accuracy')
plt.bar(indices + bar_width, test_precision, bar_width, label='Precision')
plt.bar(indices + 2 * bar_width, test_recall, bar_width, label='Recall')
plt.bar(indices + 3 * bar_width, test_f1_score, bar_width, label='F1 Score')

# Chart formatting
plt.xlabel('Models', fontsize=12)
plt.ylabel('Scores', fontsize=12)
plt.title('Comparison of Decision Tree and Random Forest Test Metrics', fontsize=14)
plt.xticks(indices + bar_width * 1.5, models)
plt.legend()

# Show the chart
plt.tight_layout()
plt.show()


# In[15]:


import matplotlib.pyplot as plt
import numpy as np

# Validation ve Test metriklerini gruplama
validation_metrics = [dt_accuracy, dt_precision, dt_recall, dt_f1, rf_accuracy, rf_precision, rf_recall, rf_f1]
test_metrics = [test_accuracy_dt, test_precision_dt, test_recall_dt, test_f1_dt, 
                test_accuracy_rf, test_precision_rf, test_recall_rf, test_f1_rf]

# Modeller ve metrik isimlerini ayarlama
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
models = ['Decision Tree', 'Random Forest']
x = np.arange(len(metrics))  # Metrik sayısı kadar indeks
bar_width = 0.35  # Çubuk genişliği

# Grafik oluşturma
plt.figure(figsize=(14, 8))

# Decision Tree için çubuklar (Validation ve Test)
plt.bar(x - bar_width/2, validation_metrics[:4], bar_width, label='Decision Tree Validation', color='blue')
plt.bar(x + bar_width/2, test_metrics[:4], bar_width, label='Decision Tree Test', color='skyblue')

# Random Forest için çubuklar (Validation ve Test)
plt.bar(x + len(metrics) - bar_width/2, validation_metrics[4:], bar_width, label='Random Forest Validation', color='green')
plt.bar(x + len(metrics) + bar_width/2, test_metrics[4:], bar_width, label='Random Forest Test', color='lightgreen')

# Grafik düzeni
plt.xlabel('Metrics', fontsize=14)
plt.ylabel('Scores', fontsize=14)
plt.title('Validation and Test Metrics Comparison', fontsize=16)
plt.xticks(np.concatenate([x - bar_width/2, x + len(metrics)]), metrics * 2, fontsize=12)
plt.legend(loc='best', fontsize=10)
plt.tight_layout()

# Göster
plt.show()


# In[16]:


param_grid_rf = {
    'n_estimators': [50, 100, 200],   # Number of trees
    'max_depth': [None, 10, 20, 30],  # Maximum depth
    'min_samples_split': [2, 5, 10],  # The minimum number of samples for branching
    'min_samples_leaf': [1, 2, 4]     # The minimum number of samples in the leaf node
}


# In[17]:


from sklearn.model_selection import GridSearchCV

grid_search_rf = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid_rf,
    scoring='accuracy',  # Choose the best model according to the accuracy rate
    cv=5,                #5-fold cross-validation
    n_jobs=-1,           # All processors for parallel processing
    verbose=2            # Display of information during operation
)


# In[18]:


grid_search_rf.fit(X_train_scaled, y_train)


# In[19]:


best_params_rf = grid_search_rf.best_params_
best_score_rf = grid_search_rf.best_score_

best_params_rf, best_score_rf


# In[20]:


# Import necessary libraries
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier

# The best hyperparameters after Grid Search
best_params_rf = grid_search_rf.best_params_
print("Best Parameters:", best_params_rf)

# Rebuild the Random Forest model with the best parameters
rf_model_optimized = RandomForestClassifier(**best_params_rf, random_state=42)

# Retrain the model
rf_model_optimized.fit(X_train_scaled, y_train)

# Evaluate the optimized model on the validation set
y_val_pred_optimized = rf_model_optimized.predict(X_val_scaled)
val_accuracy_opt = accuracy_score(y_val, y_val_pred_optimized)
val_precision_opt = precision_score(y_val, y_val_pred_optimized)
val_recall_opt = recall_score(y_val, y_val_pred_optimized)
val_f1_opt = f1_score(y_val, y_val_pred_optimized)

print("\nOptimized Random Forest Metrics (Validation Set):")
print(f"Accuracy: {val_accuracy_opt:.2f}")
print(f"Precision: {val_precision_opt:.2f}")
print(f"Recall: {val_recall_opt:.2f}")
print(f"F1 Score: {val_f1_opt:.2f}")

# Evaluate the optimized model on the test set
y_test_pred_optimized = rf_model_optimized.predict(X_test_scaled)
test_accuracy_opt = accuracy_score(y_test, y_test_pred_optimized)
test_precision_opt = precision_score(y_test, y_test_pred_optimized)
test_recall_opt = recall_score(y_test, y_test_pred_optimized)
test_f1_opt = f1_score(y_test, y_test_pred_optimized)

print("\nOptimized Random Forest Metrics (Test Set):")
print(f"Accuracy: {test_accuracy_opt:.2f}")
print(f"Precision: {test_precision_opt:.2f}")
print(f"Recall: {test_recall_opt:.2f}")
print(f"F1 Score: {test_f1_opt:.2f}")


# In[ ]:





# In[ ]:




