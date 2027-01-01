# Day 05 — runnable code examples
# Source: ../days/day-05.md
# Run: python code/day-05.py

# Example 1
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X, y = make_regression(n_samples=300, n_features=3, noise=12, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

mse = np.mean((y_test - pred) ** 2)
print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mse)
print("RMSE:", np.sqrt(mse))
print("R2:", r2_score(y_test, pred))


# Example 2
import torch
from torch import nn

target = torch.tensor([1., 0., 1.])
prob = torch.tensor([0.9, 0.2, 0.7])
eps = 1e-7
manual_bce = -(target * torch.log(prob + eps)
               + (1 - target) * torch.log(1 - prob + eps)).mean()

criterion = nn.BCELoss()
print("Manual BCE:", manual_bce.item())
print("PyTorch BCE:", criterion(prob, target).item())