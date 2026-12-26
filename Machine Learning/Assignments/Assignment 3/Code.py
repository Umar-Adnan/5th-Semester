import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ==========================================
# QUESTION 1: Min-Max Normalization [0, 1]
# ==========================================
print("=== QUESTION 1: Min-Max Normalization ===")
q1_data = np.array([10, 20, 30, 40, 50])
q1_min, q1_max = q1_data.min(), q1_data.max()
q1_norm = (q1_data - q1_min) / (q1_max - q1_min)

print(f"Original Data: {q1_data}")
print(f"Min: {q1_min}, Max: {q1_max}")
print(f"Normalized [0, 1]: {q1_norm}\n")


# ==========================================
# QUESTION 2: Min-Max Normalization of 60
# ==========================================
print("=== QUESTION 2: Min-Max Normalization (Value = 60) ===")
q2_data = np.array([25, 40, 55, 70, 85])
q2_min, q2_max = q2_data.min(), q2_data.max()
val_to_norm = 60
q2_val_norm = (val_to_norm - q2_min) / (q2_max - q2_min)

print(f"Dataset: {q2_data}")
print(f"Min: {q2_min}, Max: {q2_max}")
print(f"Normalized value of {val_to_norm}: {q2_val_norm:.4f}\n")


# ==========================================
# QUESTION 3: Z-Score Normalization
# ==========================================
print("=== QUESTION 3: Z-Score Normalization ===")
q3_data = np.array([12, 15, 18, 21, 24])
q3_mean = np.mean(q3_data)
# Population standard deviation (ddof=0) matches standard textbook/lecture formulas
q3_std = np.std(q3_data, ddof=0)
q3_z = (q3_data - q3_mean) / q3_std

print(f"Dataset: {q3_data}")
print(f"Mean: {q3_mean:.2f}")
print(f"Standard Deviation (Population): {q3_std:.4f}")
print(f"Z-Scores: {np.round(q3_z, 4)}\n")


# ==========================================
# QUESTION 4: Z-Score Normalization
# ==========================================
print("=== QUESTION 4: Z-Score Normalization ===")
q4_data = np.array([50, 60, 70, 80, 90])
q4_mean = np.mean(q4_data)
q4_std = np.std(q4_data, ddof=0)
q4_z = (q4_data - q4_mean) / q4_std

print(f"Dataset: {q4_data}")
print(f"Mean: {q4_mean:.2f}")
print(f"Standard Deviation (Population): {q4_std:.4f}")
print(f"Z-Scores: {np.round(q4_z, 4)}\n")


# ==========================================
# QUESTION 5: PCA (Standardized Data)
# ==========================================
print("=== QUESTION 5: PCA (Standardized) ===")
q5_data = np.array([[2, 3],
                    [4, 5],
                    [6, 7],
                    [8, 9]], dtype=float)

# 1. Standardize the data
q5_mean = np.mean(q5_data, axis=0)
q5_std = np.std(q5_data, axis=0, ddof=0)
q5_scaled = (q5_data - q5_mean) / q5_std

# 2. Compute Covariance Matrix (using sample covariance, ddof=1)
q5_cov = np.cov(q5_scaled.T)

# 3. Find Eigenvalues and Eigenvectors
q5_eigvals, q5_eigvecs = np.linalg.eig(q5_cov)

# Sort descending
idx5 = np.argsort(q5_eigvals)[::-1]
q5_eigvals = q5_eigvals[idx5]
q5_eigvecs = q5_eigvecs[:, idx5]

# 4. First Principal Component
pc1_q5 = q5_eigvecs[:, 0]

print("Standardized Data:\n", q5_scaled)
print("Covariance Matrix:\n", q5_cov)
print("Eigenvalues:", np.round(q5_eigvals, 4))
print("Eigenvectors (columns):\n", np.round(q5_eigvecs, 4))
print("First Principal Component (PC1):", np.round(pc1_q5, 4), "\n")


# ==========================================
# QUESTION 6: PCA & Projection
# ==========================================
print("=== QUESTION 6: PCA & Data Projection ===")
q6_data = np.array([[1, 2],
                    [3, 4],
                    [5, 6],
                    [7, 8]], dtype=float)

# Center the data
q6_mean = np.mean(q6_data, axis=0)
q6_centered = q6_data - q6_mean

# 1. Compute Covariance Matrix (sample covariance, ddof=1)
q6_cov = np.cov(q6_centered.T)

# 2. Find Eigenvalues and Eigenvectors
q6_eigvals, q6_eigvecs = np.linalg.eig(q6_cov)

# Sort descending
idx6 = np.argsort(q6_eigvals)[::-1]
q6_eigvals = q6_eigvals[idx6]
q6_eigvecs = q6_eigvecs[:, idx6]

# 3. Select PC with maximum variance
pc1_q6 = q6_eigvecs[:, 0]

# 4. Project data onto the new principal axis
q6_projected = q6_centered @ pc1_q6

print("Centered Data:\n", q6_centered)
print("Covariance Matrix:\n", q6_cov)
print("Eigenvalues:", np.round(q6_eigvals, 4))
print("Eigenvectors (columns):\n", np.round(q6_eigvecs, 4))
print("Principal Component with Max Variance (PC1):", np.round(pc1_q6, 4))
print("Projected Data (1D):", np.round(q6_projected, 4), "\n")


# ==========================================
# QUESTION 7: Data Preprocessing, Z-Score Outlier Removal, Min-Max & K-Means
# ==========================================
print("=== QUESTION 7: Customer Dataset Preprocessing & K-Means ===")
raw_data = {
    'ID': [201, 202, 203, 204, 205, 206, 207, 208, 208],
    'Age': [25, 32, np.nan, 41, 29, 35, 45, 27, 27],
    'Monthly_Spend': [45000, 55000, 60000, 70000, -10000, 'error', 30000, 65000, 650000],
    'Visits': [12, 15, 18, np.nan, 10, 14, 25, 11, 11],
    'Plan': ['A', 'B', 'A', 'C', 'B', 'A', 'C', 'B', 'B'],
    'Gender': ['F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'M']
}
df = pd.DataFrame(raw_data)
print("Raw Dataset:\n", df, "\n")

# (c) Remove duplicate record by ID (keeping the first valid occurrence of ID 208)
# Note: Row 9 has ID 208 with Monthly_Spend 650000 (typo/duplicate of ID 208)
df = df.drop_duplicates(subset=['ID'], keep='first').reset_index(drop=True)
print("After removing duplicate ID 208:\n", df, "\n")

# (b) Identify & correct inconsistent/invalid entries (non-numeric 'error' & negative -10000)
df['Monthly_Spend'] = pd.to_numeric(df['Monthly_Spend'], errors='coerce')
df.loc[df['Monthly_Spend'] < 0, 'Monthly_Spend'] = np.nan

# (a) Fill missing values using mean imputation (or median)
df['Age'] = df['Age'].fillna(df['Age'].mean()).round(2)
df['Monthly_Spend'] = df['Monthly_Spend'].fillna(df['Monthly_Spend'].mean()).round(2)
df['Visits'] = df['Visits'].fillna(df['Visits'].mean()).round(2)
print("After fixing invalid entries & imputing missing values:\n", df, "\n")

# (d) Identify and remove outliers using Z-Score method (|Z| > 2)
for col in ['Monthly_Spend', 'Visits']:
    mean_c = df[col].mean()
    std_c = df[col].std(ddof=0)
    df[f'{col}_Z'] = (df[col] - mean_c) / std_c
    print(f"{col} -> Mean: {mean_c:.2f}, Std: {std_c:.2f}")

print("\nDataset with Z-Scores:\n", df[['ID', 'Monthly_Spend', 'Monthly_Spend_Z', 'Visits', 'Visits_Z']], "\n")

df_clean = df[(df['Monthly_Spend_Z'].abs() <= 2) & (df['Visits_Z'].abs() <= 2)].copy().reset_index(drop=True)
df_clean = df_clean.drop(columns=['Monthly_Spend_Z', 'Visits_Z'])
print("Dataset after removing outliers (|Z| > 2):\n", df_clean, "\n")

# (e) Min-Max Normalization on updated Monthly_Spend and Visits
for col in ['Monthly_Spend', 'Visits']:
    c_min, c_max = df_clean[col].min(), df_clean[col].max()
    df_clean[f'{col}_Norm'] = (df_clean[col] - c_min) / (c_max - c_min)

print("After Min-Max Normalization:\n", df_clean[['ID', 'Monthly_Spend', 'Monthly_Spend_Norm', 'Visits', 'Visits_Norm']], "\n")

# (f) K-Means Clustering on normalized Monthly_Spend and Visits (k=2)
X_kmeans = df_clean[['Monthly_Spend_Norm', 'Visits_Norm']].values
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df_clean['Cluster'] = kmeans.fit_predict(X_kmeans)

print("Final Dataset with K-Means Clusters:\n", df_clean[['ID', 'Monthly_Spend', 'Visits', 'Monthly_Spend_Norm', 'Visits_Norm', 'Cluster']])
print("\nCluster Centroids (Normalized Space):\n", np.round(kmeans.cluster_centers_, 4))

# Optional Visualization for Question 7(f)
plt.figure(figsize=(6, 4))
scatter = plt.scatter(df_clean['Monthly_Spend_Norm'], df_clean['Visits_Norm'],
                      c=df_clean['Cluster'], cmap='viridis', s=120, edgecolors='k')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            c='red', marker='X', s=200, label='Centroids')
for i, txt in enumerate(df_clean['ID']):
    plt.annotate(f"ID {txt}", (df_clean['Monthly_Spend_Norm'][i] + 0.02, df_clean['Visits_Norm'][i] + 0.02))
plt.title('K-Means Clustering (Monthly Spend vs Visits)')
plt.xlabel('Normalized Monthly Spend')
plt.ylabel('Normalized Visits')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()