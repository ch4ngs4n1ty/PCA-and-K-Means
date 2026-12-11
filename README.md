# PCA + K-Means
**Python · NumPy · pandas · scikit-learn**

Explore shopping-cart features through covariance-based principal component analysis, then cluster the two-dimensional projection with K-Means.

![Four K-Means clusters on the PCA projection](kmeans_clusters_k4.png)

## Analysis pipeline

1. Read the shopping-cart CSV and remove the identifier column.
2. Compute the covariance matrix and its eigenvectors/eigenvalues.
3. Mean-center the observations and project onto the first two components.
4. Fit four clusters with `KMeans(n_clusters=4, random_state=42)`.
5. Export plots, loadings, cluster centers, and a projection back into feature space.

## Reproduce

Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib scikit-learn
python HW_07_main.py
```

The required input is [HW_CLUSTERING_SHOPPING_CART_v2245a.csv](HW_CLUSTERING_SHOPPING_CART_v2245a.csv).

| Output | What to inspect |
| --- | --- |
| [cumulative_plot.png](cumulative_plot.png) | Cumulative normalized eigenvalues |
| [pca_scatter.png](pca_scatter.png) | First two principal components |
| [kmeans_clusters_k4.png](kmeans_clusters_k4.png) | Four clusters and their centers |
| [reprojected_cluster_centers.csv](reprojected_cluster_centers.csv) | Projected centers in feature coordinates |
| [HW_07_writeup.pdf](HW_07_writeup.pdf) | Original interpretation |

Running the script overwrites these generated outputs.

## Interpretation boundaries

PCA uses covariance, not variance-standardized features, so feature scale influences the result. K-Means is fitted in two dimensions, not the original feature space. The exported back-projection does **not** add the feature means back; interpret it as centered coordinates, not original-scale category totals. Library versions are not pinned, so numerical results may vary.

Coursework by **Ethan Chang and Jacky Chan**. The original analysis and data are preserved.
