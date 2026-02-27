import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

# ==============================
# 1. 讀入資料
# ==============================
df = pd.read_csv("diabetes_data.csv")

print("原始資料形狀:", df.shape)

# ==============================
# 2. 分離 X 和 y
# ==============================
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ==============================
# 3. 計算 Pearson 相關矩陣
# ==============================
corr_matrix = X.corr(method='pearson')

plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix, annot=False, cmap="coolwarm")
plt.title("Pearson Correlation Matrix")
plt.show()

# ==============================
# 4. 移除高度相關特徵
# ==============================
threshold = 0.85

# 取上三角矩陣
upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

# 找出要刪除的欄位
to_drop = [column for column in upper.columns if any(abs(upper[column]) > threshold)]

print("刪除高度相關特徵:", to_drop)

X_reduced = X.drop(columns=to_drop)

print("篩選後特徵數:", X_reduced.shape[1])

# ==============================
# 5. 標準化
# ==============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_reduced)

# ==============================
# 6. 切分訓練測試資料
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==============================
# 7. 建立 Logistic Regression 模型
# ==============================
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ==============================
# 8. 預測與評估
# ==============================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

print("\n分類報告:")
print(classification_report(y_test, y_pred))

auc = roc_auc_score(y_test, y_prob)
print("AUC:", auc)

# ==============================
# 9. 交叉驗證
# ==============================
cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='roc_auc')
print("5-fold CV AUC:", np.mean(cv_scores))