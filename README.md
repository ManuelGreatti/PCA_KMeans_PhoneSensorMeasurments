# PCA_KMeans_PhoneSensorMeasurments
Unsupervised dimensionality reduction (PCA) and clustering (K-Means) on the UCI Human Activity Recognition (HAR) smartphone sensor dataset.

# Human Activity Recognition — PCA & K-Means Clustering

An unsupervised machine learning project that compresses 561 correlated smartphone accelerometer and gyroscope features using **Principal Component Analysis (PCA)** and groups human motion patterns using **K-Means Clustering**, then compares the discovered clusters against 6 true activity labels.

## Dataset

This project uses the **UCI Human Activity Recognition Using Smartphones Dataset**, downloaded automatically inside the notebook from the UCI Machine Learning Repository.

* **Total Samples:** 10,299 windows of sensor recordings (`7,352` train / `2,947` test — preserving the original ~71% / 29% subject-disjoint split)
* **Features:** 561 continuous numerical features (`float64`), with `0` missing values and `0` zero-variance columns
* **Activity Labels (held out during training, used only for evaluation):**
  * `LAYING` — 1,944 samples
  * `STANDING` — 1,906 samples
  * `SITTING` — 1,777 samples
  * `WALKING` — 1,722 samples
  * `WALKING_UPSTAIRS` — 1,544 samples
  * `WALKING_DOWNSTAIRS` — 1,406 samples

## Workflow

1. **Automated Data Acquisition & Exploration:** Download and extract the UCI HAR archive, inspect feature distributions (comparing `tBodyAcc-mean()-X` vs. `tBodyAccMag-mean()`), and visualize sensor redundancy using a correlation heatmap.
2. **Leakage-Free Standardization:** Fit `StandardScaler` exclusively on `X_train`, then transform both `X_train` and `X_test`.
3. **Dimensionality Reduction (PCA):** Fit PCA on the standardized training data to retain at least 90% of total variance, reducing **561 features down to 63 principal components** (removing 498 dimensions while keeping **90.05%** of variance; the first 2 PCs alone capture **57.36%**).
4. **K-Means Clustering:** Evaluate `k = 2` through `k = 10` using the **Elbow Method (Inertia)** and **Silhouette Score**, then train the final model with `k = 6` (`random_state=42`, `n_init=10`) on the 63-dimensional PCA space without using labels.
5. **Visualization & Cluster Alignment:** Plot clusters and centroids in 2D PCA space (PC1 vs. PC2) and evaluate how unsupervised clusters map to the 6 physical activities.

## Key Results

| Metric | Value |
|---|---|
| Original Feature Dimensions | 561 |
| PCA Components (≥ 90% Variance) | 63 (90.05% retained) |
| Variance in First 2 PCs | 57.36% |
| Training Inertia (`k = 6`) | 1,409,648.52 |
| Training Silhouette Score (`k = 6`) | 0.1405 |

*Note:* The Silhouette Score peaks at `k = 2`, reflecting the strong natural separation between **stationary** (sitting, standing, laying) and **dynamic** (walking, walking upstairs/downstairs) activities. At `k = 6`, overlapping movement signatures produce a modest positive Silhouette Score (`0.1405`).

## Run the analysis

### Option 1: Run in Google Colab
Click the **Open in Colab** badge at the top of `har_pca_kmeans.ipynb` and run all cells—the dataset downloads automatically.

### Option 2: Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/har-pca-kmeans.git
cd har-pca-kmeans
pip install -r requirements.txt
jupyter notebook har_pca_kmeans.ipynb
