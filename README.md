# PCA_KMeans_PhoneSensorMeasurments

Another unsupervised machine learning method that compresses 561 correlated smartphone accelerometer and gyroscope features using **Principal Component Analysis (PCA)** and groups human motion patterns (dymanics and static) using **K-Means Clustering**, then compares the discovered clusters against 6 true activity labels.

## Dataset

This project uses the **UCI Human Activity Recognition Using Smartphones Dataset**.

* **Total Samples:** 10,299 windows of sensor recordings (already divided as `7,352` train / `2,947` test)
* **Features:** 561 continuous numerical features (`float64`), with `0` missing values and `0` zero-variance columns
* **Activity Labels** (used only for final evaluation and accuracy of the model):
  * `LAYING` — 1,944 samples
  * `STANDING` — 1,906 samples
  * `SITTING` — 1,777 samples
  * `WALKING` — 1,722 samples
  * `WALKING_UPSTAIRS` — 1,544 samples
  * `WALKING_DOWNSTAIRS` — 1,406 samples

## Pipeline

1. **EDA:** Download and extract the UCI HAR archive, inspect feature distributions (comparing `tBodyAcc-mean()-X` vs. `tBodyAccMag-mean()`), and visualize sensor redundancy using a correlation heatmap.
2. **Standardization:** Fit `StandardScaler` exclusively on `X_train`, then transform both `X_train` and `X_test`.
3. **Dimensionality Reduction (PCA):** Fit PCA on the standardized training data to retain at least 90% of total variance, reducing 561 features down to 63 principal components (removing 498 dimensions while keeping 90.05% of variance; the first 2 PCs alone retain 57.36%).
4. **K-Means Clustering:** Evaluate different values of k, from `k = 2` to `k = 10`, applying the **Elbow Method ** and **Silhouette Score**, then train the final model with `k = 6` (`random_state=42`, `n_init=10`) on the 63-dimensional PCA space without using labels.
5. **Visualization:** Plot clusters and centroids in 2D PCA space (PC1 vs. PC2) and evaluate how unsupervised clusters map to the 6 physical activities.

## Results

| Metric | Value |
|---|---|
| Original Feature Dimensions | 561 |
| PCA Components (≥ 90% Variance) | 63 (90.05% retained) |
| Variance in First 2 PCs | 57.36% |
| Training Inertia (`k = 6`) | 1,409,648.52 |
| Training Silhouette Score (`k = 6`) | 0.1405 |

*Note:* The Silhouette Score peaks at `k = 2`, representing the separation between **stationary** (sitting, standing, laying) and **dynamic** (walking, walking upstairs/downstairs) activities. At `k = 6`, overlapping movement measurements create a decently positive Silhouette Score (`0.1405`).

## Run the analysis

### Option 1: Run in Google Colab
Click the **Open in Colab** badge at the top of `har_pca_kmeans.ipynb` and run all cells—the dataset downloads automatically.

### Option 2: Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/har-pca-kmeans.git
cd har-pca-kmeans
pip install -r requirements.txt
jupyter notebook har_pca_kmeans.ipynb
