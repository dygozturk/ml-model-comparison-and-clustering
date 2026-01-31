#!/usr/bin/env python
# coding: utf-8

# In[10]:


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns


# In[20]:


# Load the dataset
data = pd.read_csv('data\spotify_tracks.csv')

# Select numerical columns
numeric_data = data[['popularity', 'duration_ms']]  # Example columns

# Display the first five rows of the dataset
print("First Five Rows of the Dataset:")
print(data.head())


# In[22]:


# Check for missing values
print("Number of Missing Values in Each Column:")
print(data.isnull().sum())


# In[12]:


# Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_data)


# In[23]:


# List to store distortion values
distortions = []

# Run the K-Means model for different k values
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_data)
    distortions.append(kmeans.inertia_)  # Record distortion values

# Elbow Method plot
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), distortions, marker='o', linestyle='-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Distortion')
plt.title('Determining k with the Elbow Method')
plt.grid(True)
plt.show()


# In[24]:


# Variables to find the best parameters
best_score = -1
best_params = {'n_clusters': None, 'n_init': None}

# Test different combinations of hyperparameters
for n_clusters in range(2, 11):  # Number of clusters (k) from 2 to 10
    for n_init in [10, 20, 30]:  # Number of initializations
        kmeans = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=42)
        labels = kmeans.fit_predict(scaled_data)
        score = silhouette_score(scaled_data, labels)
        
        if score > best_score:
            best_score = score
            best_params['n_clusters'] = n_clusters
            best_params['n_init'] = n_init

print(f"Best Silhouette Score: {best_score}")
print(f"Best Parameters: {best_params}")


# In[26]:


# Create and train the model with optimized parameters
kmeans = KMeans(
    n_clusters=best_params['n_clusters'], 
    n_init=best_params['n_init'], 
    random_state=42
)
kmeans.fit(scaled_data)

# Add cluster labels to the dataset
data['cluster'] = kmeans.labels_


# In[27]:


# Visualize the clusters with a scatter plot
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x=numeric_data['popularity'], 
    y=numeric_data['duration_ms'], 
    hue=data['cluster'], 
    palette='viridis'
)
plt.title('K-Means Clusters')
plt.xlabel('Popularity')
plt.ylabel('Duration (ms)')
plt.legend(title='Cluster')
plt.show()


# In[28]:


# Calculate the final Silhouette score
final_score = silhouette_score(scaled_data, kmeans.labels_)
print(f"Final Silhouette Score: {final_score}")


# In[29]:


# Store Silhouette scores
silhouette_scores = []

# Calculate Silhouette scores for different numbers of clusters
for k in range(2, 11):  # Number of clusters must be at least 2
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_data)
    score = silhouette_score(scaled_data, labels)
    silhouette_scores.append(score)

# Plot the Silhouette scores
plt.figure(figsize=(10, 6))
plt.plot(range(2, 11), silhouette_scores, marker='o', linestyle='-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Determining k with Silhouette Score')
plt.grid(True)
plt.show()


# In[ ]:




