# Step 1: Unsupervised Learning - K-Means, Hierarchical Clustering, and PCA

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "employee_attrition_final.csv")
output_dir = os.path.join(base_dir, "outputs")
os.makedirs(output_dir, exist_ok=True)

# load dataset (drop target column since clustering is unsupervised)
df = pd.read_csv(data_path)
X = df.drop(columns=["Attrition_Encoded"])

print("--- Step 1: Unsupervised Learning (Clustering & PCA) ---\n")
print(f"Dataset shape for clustering: {X.shape}")

# 1. Elbow Method & Silhouette Score to find best K for K-Means
inertias = []
sil_scores = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, labels))

# plot Elbow Method and Silhouette Scores
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(k_range, inertias, marker="o", color="steelblue")
axes[0].set_title("Elbow Method (Inertia vs K)")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")

axes[1].plot(k_range, sil_scores, marker="s", color="seagreen")
axes[1].set_title("Silhouette Score vs K")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_elbow_silhouette.png"), dpi=150)
plt.close()
print("Saved: 01_elbow_silhouette.png")

best_k = list(k_range)[int(np.argmax(sil_scores))]
print(f"Best K based on Silhouette Score: {best_k} (score = {max(sil_scores):.4f})")

# 2. Fit K-Means with K=3 (good balance for employee segments)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X)
kmeans_sil = silhouette_score(X, kmeans_labels)
print(f"\nK-Means (K=3) Silhouette Score: {kmeans_sil:.4f}")
print("K-Means cluster counts:")
print(pd.Series(kmeans_labels).value_counts().sort_index())

# 3. Hierarchical Clustering (Agglomerative) + Dendrogram
linked = linkage(X.iloc[:60], method="ward")  # using first 60 rows so dendrogram is readable

plt.figure(figsize=(12, 5))
dendrogram(linked, truncate_mode="lastp", p=12)
plt.title("Hierarchical Clustering Dendrogram (Ward Linkage)")
plt.xlabel("Sample Index or Cluster Size")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02_dendrogram.png"), dpi=150)
plt.close()
print("Saved: 02_dendrogram.png")

hc = AgglomerativeClustering(n_clusters=3, linkage="ward")
hc_labels = hc.fit_predict(X)
hc_sil = silhouette_score(X, hc_labels)
print(f"\nHierarchical Clustering (K=3) Silhouette Score: {hc_sil:.4f}")
print("Hierarchical cluster counts:")
print(pd.Series(hc_labels).value_counts().sort_index())

# 4. Dimensionality Reduction with PCA (2 components for visualization)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
explained_var = pca.explained_variance_ratio_
print(f"\nPCA Explained Variance Ratio: PC1={explained_var[0]:.4f}, PC2={explained_var[1]:.4f}")
print(f"Total variance explained by 2 components: {sum(explained_var)*100:.2f}%")

# plot K-Means and Hierarchical clusters in 2D PCA space
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=kmeans_labels, palette="Set1", ax=axes[0], s=40, alpha=0.8)
axes[0].set_title(f"K-Means Clusters (PCA 2D, Silhouette={kmeans_sil:.2f})")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=hc_labels, palette="Set2", ax=axes[1], s=40, alpha=0.8)
axes[1].set_title(f"Hierarchical Clusters (PCA 2D, Silhouette={hc_sil:.2f})")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_pca_clusters.png"), dpi=150)
plt.close()
print("Saved: 03_pca_clusters.png")

# save clustering summary
summary_df = pd.DataFrame([
    {"Algorithm": "K-Means (K=3)", "Silhouette Score": round(kmeans_sil, 4)},
    {"Algorithm": "Hierarchical (K=3)", "Silhouette Score": round(hc_sil, 4)},
])
summary_df.to_csv(os.path.join(output_dir, "clustering_metrics.csv"), index=False)
print("\nClustering complete!")
