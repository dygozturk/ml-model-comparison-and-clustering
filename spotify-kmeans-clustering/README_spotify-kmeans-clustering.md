# 🎵 Spotify Tracks Clustering (K-Means)

This project applies **K-Means clustering** to Spotify track data using
numerical features (example: popularity, duration). It also demonstrates
how to choose the number of clusters **k** using: - **Elbow Method** -
**Silhouette Score**

------------------------------------------------------------------------

## ✅ What's Included

-   Data loading & quick inspection
-   Missing value check
-   Feature standardization (StandardScaler)
-   K-Means training for multiple k values
-   Elbow Method plot (inertia/distortion)
-   Silhouette Score evaluation to select best k
-   Cluster visualization (scatter plot)

------------------------------------------------------------------------

## 📦 Dataset

Place your dataset file here:

    data/spotify_tracks.csv

> Note: The dataset is not committed to GitHub by default
> (size/licensing).

------------------------------------------------------------------------

## 🛠️ Setup

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## ▶️ Run

``` bash
python src/cluster.py
```

------------------------------------------------------------------------

## 📁 Suggested Structure

    spotify-kmeans-clustering/
    ├─ src/
    │  └─ cluster.py
    ├─ data/
    │  └─ spotify_tracks.csv   # ignored by git
    ├─ requirements.txt
    └─ README.md

------------------------------------------------------------------------

## 🔮 Improvements (optional)

-   Add more numerical features (danceability, energy, tempo, etc.)
-   Try alternative clustering (GMM, DBSCAN)
-   Add PCA/TSNE for better 2D visualization
-   Save cluster labels as an output CSV

------------------------------------------------------------------------

## 👩‍💻 Author

**Duygu Öztürk**\
GitHub: https://github.com/dygozturk
