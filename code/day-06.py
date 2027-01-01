# Day 06 — runnable code examples
# Source: ../days/day-06.md
# Run: python code/day-06.py

# Example 1
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 1. Load Iris dataset
iris = load_iris()
X = iris.data
y = (iris.target == 0).astype(int)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# 5. Initialize weights and bias
weights = np.zeros(X_train.shape[1])
bias = 0.0
learning_rate = 0.1
epochs = 1000

# 6. Train Logistic Regression
for epoch in range(epochs):
    z = np.dot(X_train, weights) + bias
    predictions = sigmoid(z)
    epsilon = 1e-9
    loss = -np.mean(
        y_train * np.log(predictions + epsilon)
        + (1 - y_train) * np.log(1 - predictions + epsilon)
    )
    dw = np.dot(X_train.T, predictions - y_train) / len(y_train)
    db = np.mean(predictions - y_train)
    weights -= learning_rate * dw
    bias -= learning_rate * db
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

# 7. Test model
test_probabilities = sigmoid(np.dot(X_test, weights) + bias)
y_pred = (test_probabilities >= 0.5).astype(int)
accuracy = accuracy_score(y_test, y_pred)
print("\nFinal Weights:", weights)
print("Final Bias:", bias)
print("Accuracy:", accuracy)
print("Predictions:", y_pred)
print("Actual:", y_test)


# Example 2
import torch
from torch import nn

neuron = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())
x = torch.randn(5, 4)
probabilities = neuron(x)
print(probabilities.shape)  # torch.Size([5, 1])