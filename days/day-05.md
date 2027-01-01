# Day 5 — Regression Metrics and Transformer Components

## Track A: 45-Day ML + DL Plan

### ML: Multiple regression and evaluation metrics

Multiple regression uses more than one input feature to predict a continuous target.

- MAE: average absolute error; easy to interpret in target units.
- MSE: average squared error; penalises large errors more strongly.
- RMSE: square root of MSE; returns to target units.
- R²: compares model performance with predicting the target mean. It can be negative on test data.

```python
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
```

### DL: Loss functions

- MSE is commonly used for regression.
- Binary cross-entropy is used for binary classification probabilities.
- Cross-entropy is widely used for multi-class classification.

Binary cross-entropy for target `y` and predicted probability `p`:

`-[y log(p) + (1-y) log(1-p)]`

```python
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
```

### Day 5 checkpoint

Calculate MAE, MSE and RMSE from a small set of predictions. Explain why BCE expects probabilities between zero and one.

## Track B: AI Roadmap

### Transformer components

- Multi-head attention runs several attention heads so the model can learn different relationships.
- The feed-forward network (FFN) applies learned transformations to each token representation.
- Residual connections add a block's input to its output, helping information and gradients flow.
- LayerNorm normalises activations to support stable training.

A simplified Transformer block combines attention, residual/normalisation, an FFN and another residual/normalisation step. Exact block ordering can vary between architectures.

### AI checkpoint

Describe the purpose of multi-head attention, FFN, residual connections and LayerNorm without relying on memorised definitions.