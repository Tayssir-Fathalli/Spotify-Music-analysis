#  Spotify Hit Prediction & Music Analytics

A complete Data Science project in R analyzing 114,000+ Spotify tracks to understand what makes a song a hit — from statistical exploration to machine learning prediction.

> Dataset: [Kaggle — Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset) · 114,000 tracks · 21 variables

---

## Project Pipeline

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Principal Component Analysis (PCA)
- K-Means Clustering
- Machine Learning (RF, SVM, Logistic Regression, KNN)
- Feature Importance Analysis
- Cosine Similarity Recommendation System
- Interactive Visualizations with Plotly

---

## Key Findings

- No single audio feature can predict popularity on its own
- **Random Forest** achieved the best accuracy at **~89%**, outperforming SVM, Logistic Regression and KNN (~74–75%)
- **Acousticness** is the strongest barrier to becoming a hit; **energy and loudness** are the main drivers
- K-Means (K=4) identified 4 musical families:

| Cluster | Profile | Popularity |
|---------|---------|------------|
| 1 | Energetic — Rock / Electronic | Medium |
| 2 | Acoustic — Folk / Classical | Lowest |
| 3 | **Mainstream — Pop / Hip-Hop** | **Highest** ⭐ |
| 4 | Instrumental — Jazz / Film | Medium |

---

## Technologies

`R` · `ggplot2` · `dplyr` · `FactoMineR` · `factoextra` · `randomForest` · `e1071` · `cluster` · `plotly`

---

## Value

- Helps labels detect high-potential tracks early
- Supports smarter music recommendation systems
- Reveals which audio profiles dominate mainstream success

---

**Tayssir Fathalli** — Big Data & Data Analysis, ISAMM
