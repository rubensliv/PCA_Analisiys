import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# --------------------------------------------------
# 1. Carregamento do dataset
# --------------------------------------------------
data = load_breast_cancer()
X = data.data
y = data.target

# --------------------------------------------------
# 2. Divisão treino / teste
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# --------------------------------------------------
# 3. Padronização (OBRIGATÓRIA para PCA)
# --------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==================================================
# MODELO 1 — SEM PCA
# ==================================================
model_sem_pca = LogisticRegression(max_iter=1000, random_state=42)
model_sem_pca.fit(X_train_scaled, y_train)

y_pred_sem_pca = model_sem_pca.predict(X_test_scaled)

print("\n MODELO SEM PCA")
print("Accuracy:", accuracy_score(y_test, y_pred_sem_pca))
print(classification_report(y_test, y_pred_sem_pca))

# ==================================================
# MODELO 2 — COM PCA
# ==================================================
# Mantendo 95% da variância
pca = PCA(n_components=0.95, random_state=42)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"\n Número de componentes após PCA: {pca.n_components_}")

model_com_pca = LogisticRegression(max_iter=1000, random_state=42)
model_com_pca.fit(X_train_pca, y_train)

y_pred_com_pca = model_com_pca.predict(X_test_pca)

print("\n MODELO COM PCA")
print("Accuracy:", accuracy_score(y_test, y_pred_com_pca))
print(classification_report(y_test, y_pred_com_pca))
