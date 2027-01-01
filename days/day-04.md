# Day 4 — Generalisation, Data Loading and Attention

## Track A: 45-Day ML + DL Plan

### ML: Train, validation and test sets

- Training data is used to fit model parameters.
- Validation data helps compare models and tune settings.
- Test data estimates performance on unseen data after decisions are complete.
- Data leakage occurs when information unavailable at prediction time influences training.
- Overfitting occurs when a model learns training details that do not generalise.
- Bias is error from overly simple assumptions; variance is sensitivity to the training sample.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
X = np.linspace(-3, 3, 120).reshape(-1, 1)
y = X[:, 0] ** 2 + rng.normal(0, 1, len(X))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

train_errors, test_errors = [], []
degrees = range(1, 11)

for degree in degrees:
    poly = PolynomialFeatures(degree=degree)
    Xtr = poly.fit_transform(X_train)
    Xte = poly.transform(X_test)
    model = LinearRegression().fit(Xtr, y_train)
    train_errors.append(mean_squared_error(y_train, model.predict(Xtr)))
    test_errors.append(mean_squared_error(y_test, model.predict(Xte)))

plt.plot(list(degrees), train_errors, label="Train error")
plt.plot(list(degrees), test_errors, label="Test error")
plt.xlabel("Polynomial degree")
plt.ylabel("MSE")
plt.legend()
plt.show()
```

### DL: Dataset and DataLoader

A Dataset defines how one sample is retrieved. A DataLoader batches samples and can shuffle their order.

```python
import torch
from torch.utils.data import Dataset, DataLoader

class NumberDataset(Dataset):
    def __init__(self):
        self.x = torch.arange(10, dtype=torch.float32).reshape(-1, 1)
        self.y = 2 * self.x + 1

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]

loader = DataLoader(NumberDataset(), batch_size=4, shuffle=True)
for batch_x, batch_y in loader:
    print(batch_x.flatten().tolist(), batch_y.flatten().tolist())
```

### Day 4 checkpoint

Identify overfitting from the train/test error plot. Explain why the test set should not be repeatedly used to tune the model.

## Track B: AI Roadmap

### Attention: Query, Key and Value

In self-attention, each token is transformed into a Query (Q), Key (K) and Value (V). Query-Key similarity determines how strongly tokens attend to one another; the weights are used to combine Value vectors.

Scaled dot-product attention:

`Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V`

At this stage, focus on the roles of Q, K and V and trace a small example conceptually. Do not confuse attention weights with the final token probabilities.

### AI checkpoint

Explain in plain language: what does a query look for, what does a key represent, and what information does a value carry?