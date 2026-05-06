import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Split data
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

# ======================
# Decision Tree (Gini)
# ======================
dt_gini = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
dt_gini.fit(X_train, y_train)

y_pred_gini = dt_gini.predict(X_test)

print("Decision Tree (Gini) Results:")
print("Accuracy Score:", accuracy_score(y_test, y_pred_gini))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_gini))
print("\nClassification Report:\n", classification_report(y_test, y_pred_gini))

# Plot the Tree Structure
plt.figure(figsize=(12, 8))
plot_tree(dt_gini, feature_names=data.feature_names, class_names=data.target_names, filled=True)
plt.title("Decision Tree Visualization (Gini)")
plt.show()

# ======================
# Decision Tree (Entropy)
# ======================
dt_entropy = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
dt_entropy.fit(X_train, y_train)

y_pred_entropy = dt_entropy.predict(X_test)

print("\nDecision Tree (Entropy) Results:")
print("Accuracy Score:", accuracy_score(y_test, y_pred_entropy))

# Plot Feature Importance
plt.figure(figsize=(8, 5))
plt.barh(data.feature_names, dt_entropy.feature_importances_)
plt.xlabel("Importance Score")
plt.title("Feature Importances (Entropy Model)")
plt.show()