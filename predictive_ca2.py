import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


df = pd.read_csv("C:\\Users\\suraj\\Downloads\\Death_rates_for_suicide__by_sex__race__Hispanic_origin__and_age__United_States.csv")

df = df.dropna(subset=["ESTIMATE"])
df = df[["YEAR", "AGE", "STUB_NAME", "STUB_LABEL", "ESTIMATE"]]

encoder = LabelEncoder()
for col in ["AGE", "STUB_NAME", "STUB_LABEL"]:
    df[col] = encoder.fit_transform(df[col])

print("Data Preprocessing Completed")
print(df.head())


plt.figure()
sns.histplot(df["ESTIMATE"], kde=True)
plt.title("Distribution of Suicide Death Rates")
plt.xlabel("Death Rate")
plt.ylabel("Frequency")
plt.show()


X = df[["YEAR", "AGE", "STUB_NAME", "STUB_LABEL"]]
y = df["ESTIMATE"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print("\nLinear Regression Performance:")
print("MAE:", mean_absolute_error(y_test, lr_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))
print("R2:", r2_score(y_test, lr_pred))

plt.figure()
plt.scatter(y_test, lr_pred)
plt.xlabel("Actual Death Rate")
plt.ylabel("Predicted Death Rate")
plt.title("Linear Regression: Actual vs Predicted")
plt.show()


rf_reg = RandomForestRegressor(n_estimators=200, random_state=42)
rf_reg.fit(X_train, y_train)
rf_pred = rf_reg.predict(X_test)

print("\nRandom Forest Regression Performance:")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2:", r2_score(y_test, rf_pred))

importance = pd.Series(
    rf_reg.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure()
importance.plot(kind="bar")
plt.title("Feature Importance - Random Forest")
plt.ylabel("Importance Score")
plt.show()


df["risk_level"] = pd.cut(
    df["ESTIMATE"],
    bins=[0, df["ESTIMATE"].quantile(0.33),
          df["ESTIMATE"].quantile(0.66),
          df["ESTIMATE"].max()],
    labels=[0, 1, 2]
)

X_cls = X
y_cls = df["risk_level"]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(Xc_train, yc_train)
yc_pred = clf.predict(Xc_test)

print("\nClassification Performance: ")
print("Accuracy:", accuracy_score(yc_test, yc_pred))
print("Precision:", precision_score(yc_test, yc_pred, average="weighted"))
print("Recall:", recall_score(yc_test, yc_pred, average="weighted"))
print("F1 Score:", f1_score(yc_test, yc_pred, average="weighted"))

cm = confusion_matrix(yc_test, yc_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method for K-Means")
plt.show()

kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nK-Means Clustering Applied")
print(df["cluster"].value_counts())



pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\nPCA Completed")
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["cluster"])
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA with K-Means Clusters")
plt.show()


cv_scores = cross_val_score(
    rf_reg, X, y, cv=5, scoring="r2"
)

print("\nCross Validation (Random Forest Regression):")
print("CV Scores:", cv_scores)
print("Average R2:", cv_scores.mean())
