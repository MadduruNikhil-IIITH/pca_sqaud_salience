import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load dataset
df = pd.read_csv('squad_salience_features_train.csv')
X = df.drop(['qids', 'sentence_id', 'sentence', 'label'], axis=1)
y = df['label']
X = X.fillna(0)

# Debug dataset dimensions
logger.info(f"Dataset Shape: {X.shape}")
logger.info(f"Number of Samples: {X.shape[0]}")
logger.info(f"Number of Features: {X.shape[1]}")

# Step 1: Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 2: Compute eigenvectors and eigenvalues
pca = PCA()
X_pca = pca.fit_transform(X_scaled)
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

# Determine number of components for 95% variance
max_components_full = min(X.shape[0], X.shape[1])
n_components = np.argmax(cumulative_variance >= 0.95) + 1
if n_components > max_components_full:
    logger.warning(f"Reducing n_components from {n_components} to {max_components_full} for full dataset")
    n_components = max_components_full
print(f"New Dimension (Components for 95% Variance): {n_components}")

# Apply PCA with selected components
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

# Step 3: Evaluate model performance before and after PCA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Adjust n_components for training data
max_components_train = min(X_train_scaled.shape[0], X_train_scaled.shape[1])
n_components_train = min(n_components, max_components_train)
logger.info(f"Using {n_components_train} components for training data")
pca_train = PCA(n_components=n_components_train)
X_train_pca = pca_train.fit_transform(X_train_scaled)
X_test_pca = pca_train.transform(X_test_scaled)

# Train LogisticRegression before PCA
clf_before = LogisticRegression(random_state=42, max_iter=1000)
clf_before.fit(X_train_scaled, y_train)
y_pred_before = clf_before.predict(X_test_scaled)
f1_before = f1_score(y_test, y_pred_before)
acc_before = accuracy_score(y_test, y_pred_before)

# Train LogisticRegression after PCA
clf_after = LogisticRegression(random_state=42, max_iter=1000)
clf_after.fit(X_train_pca, y_train)
y_pred_after = clf_after.predict(X_test_pca)
f1_after = f1_score(y_test, y_pred_after)
acc_after = accuracy_score(y_test, y_pred_after)

print(f"Before PCA - F1 Score: {f1_before:.4f}, Accuracy: {acc_before:.4f}")
print(f"After PCA - F1 Score: {f1_after:.4f}, Accuracy: {acc_after:.4f}")

# Most useful features
feature_coefficients = pd.DataFrame({
    'feature': X.columns,
    'coefficient': np.abs(clf_before.coef_[0])
}).sort_values(by='coefficient', ascending=False)
print("\nTop 5 Most Useful Features (Before PCA, Absolute Coefficients):")
print(feature_coefficients.head())

# Save feature coefficients to CSV
feature_coefficients.to_csv('feature_coefficients.csv', index=False)

# Principal component vectors (loadings)
print("\nPrincipal Component Vectors (Loadings):")
loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=[f'PC{i+1}' for i in range(n_components)])
print(loadings)

# Save PCA results to JSON
pca_results = {
    'n_components': int(n_components),
    'explained_variance_ratio': explained_variance_ratio.tolist(),
    'cumulative_variance': cumulative_variance.tolist(),
    'f1_before': float(f1_before),
    'accuracy_before': float(acc_before),
    'f1_after': float(f1_after),
    'accuracy_after': float(acc_after),
    'top_features': feature_coefficients.head().to_dict(orient='records'),
    'loadings': loadings.to_dict(orient='index')
}
with open('pca_results/result.json', 'w') as f:
    json.dump(pca_results, f, indent=4)

# Visualization: Original data
plt.figure(figsize=(10, 6))
scatter = sns.scatterplot(x=X['bigram_surprisal'], y=X['gpt_surprisal'], hue=y, palette='viridis')
plt.title('Original Data: Bigram Surprisal vs GPT Surprisal')
plt.xlabel('Bigram Surprisal')
plt.ylabel('GPT Surprisal')
plt.legend(title='Salient Sentence', labels=['Non-Salient (0)', 'Salient (1)'])
plt.savefig('pca_results/original_data_bigram_gpt.png')
plt.show()

# Visualization: Pair plot for top 5 features
top_features = feature_coefficients['feature'].head(5).tolist()
pair_plot_df = X[top_features].copy()
pair_plot_df['label'] = y
pair_plot = sns.pairplot(pair_plot_df, hue='label', palette='viridis')
pair_plot._legend.set_title('Salient Sentence')
plt.setp(pair_plot._legend.get_texts(), text=['Non-Salient (0)', 'Salient (1)'])
plt.suptitle('Pair Plot of Top 5 Features', y=1.02)
plt.savefig('pca_results/original_data_pair_plot.png')
plt.show()

# Visualization: Correlation heatmap
plt.figure(figsize=(12, 8))
heatmap = sns.heatmap(X[top_features].corr(), annot=True, cmap='coolwarm', center=0, cbar_kws={'label': 'Correlation Coefficient'})
plt.title('Correlation Heatmap of Top 5 Features')
plt.savefig('pca_results/correlation_heatmap.png')
plt.show()

# Visualization: PCA-transformed data
plt.figure(figsize=(10, 6))
scatter = sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='viridis')
plt.title('PCA-Transformed Data (PC1 vs PC2)')
plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.legend(title='Salient Sentence', labels=['Non-Salient (0)', 'Salient (1)'])
plt.savefig('pca_results/pca_transformed_visualization.png')
plt.show()

# Scree plot
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, marker='o', label='Individual Explained Variance')
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', label='Cumulative Explained Variance')
plt.axvline(x=n_components, color='r', linestyle='--', label=f'95% Variance (PC{n_components})')
plt.title('Scree Plot')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.legend()
plt.savefig('pca_results/scree_plot.png')
plt.show()

# Visualize principal component loadings
top_features_pc1 = loadings['PC1'].abs().sort_values(ascending=False).head(5)
top_features_pc2 = loadings['PC2'].abs().sort_values(ascending=False).head(5)
plt.figure(figsize=(10, 6))
plt.bar(top_features_pc1.index, top_features_pc1.values, alpha=0.5, label='PC1 Loadings')
plt.bar(top_features_pc2.index, top_features_pc2.values, alpha=0.5, label='PC2 Loadings')
plt.title('Top Feature Loadings for PC1 and PC2')
plt.xlabel('Features')
plt.ylabel('Absolute Loading Value')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig('pca_results/pc_loadings_visualization.png')

# Save PCA-transformed data
pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_components)])
pca_df['sentence_id'] = df['sentence_id']
pca_df['label'] = df['label']
pca_df.to_csv('pca_results/squad_pca_features.csv', index=False)

# Additional findings
print("\nInteresting Findings:")
print(f"- Total variance explained by {n_components} components: {cumulative_variance[n_components-1]:.4f}")
print(f"- Top features in PC1: {', '.join(top_features_pc1.index)}")
print(f"- Top features in PC2: {', '.join(top_features_pc2.index)}")
print("- LogisticRegression may show reduced performance compared to non-linear models if features have complex relationships.")
print(f"- Scree plot elbow at PC{n_components} indicates sufficient variance capture.")