# QUESTION 5 - Stochastic Gradient Descent

import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = load_diabetes()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Split data
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SGD Model
sgd = SGDRegressor(max_iter=1000, learning_rate='constant', eta0=0.01)
sgd.fit(X_train, y_train)

# Prediction
y_pred = sgd.predict(X_test)

# Results
print("SGD Results:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))