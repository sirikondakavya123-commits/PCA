import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv(
    "data/cleaned_wine.csv"
)

X = df.select_dtypes(include="number")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    X_pca,
    columns=["PC1", "PC2"]
)

pca_df.to_csv(
    "data/pca_transformed.csv",
    index=False
)

joblib.dump(
    pca,
    "models/pca_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("PCA Model Saved")

print(
    "Explained Variance Ratio:",
    pca.explained_variance_ratio_
)