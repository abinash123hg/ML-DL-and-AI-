# Day 7 — Project and Weekly Review

## Track A: 45-Day ML + DL Plan

### Project: House-price prediction

Goal: predict a continuous house-price value from size, bedrooms and age. The example below generates synthetic data for practice; it is not real market data.

### ML: Scikit-learn LinearRegression

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

rng = np.random.default_rng(42)
n = 300
size = rng.integers(700, 3000, n)
bedrooms = rng.integers(1, 6, n)
age = rng.integers(0, 35, n)

X = np.column_stack([size, bedrooms, age])
y = 0.025 * size + 4 * bedrooms - 0.5 * age + 10
y = y + rng.normal(0, 4, n)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression().fit(X_train, y_train)
pred = model.predict(X_test)

mse = mean_squared_error(y_test, pred)
print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mse)
print("RMSE:", np.sqrt(mse))
print("R2:", r2_score(y_test, pred))
print("Weights:", model.coef_)
print("Bias:", model.intercept_)
print("New house prediction:", model.predict([[1600, 3, 4]])[0])
```

### DL: PyTorch MLP on the same data

```python
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(42)
n = 300
size = rng.integers(700, 3000, n)
bedrooms = rng.integers(1, 6, n)
age = rng.integers(0, 35, n)
X = np.column_stack([size, bedrooms, age]).astype(np.float32)
y = (0.025 * size + 4 * bedrooms - 0.5 * age + 10
     + rng.normal(0, 4, n)).astype(np.float32).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

Xt = torch.tensor(X_train)
yt = torch.tensor(y_train)
Xv = torch.tensor(X_test)

class HousePriceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)

torch.manual_seed(42)
model = HousePriceMLP()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(500):
    model.train()
    pred = model(Xt)
    loss = loss_fn(pred, yt)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    test_pred = model(Xv).numpy()

rmse = np.sqrt(mean_squared_error(y_test, test_pred))
print("PyTorch MLP test RMSE:", rmse)
```

Compare the test RMSE from both models. Since the synthetic target is mostly linear, LinearRegression may perform as well as or better than the MLP. That is a useful result, not a failure.

### Project summary template

1. **Goal:** predict house price from three input features.
2. **Data:** synthetic educational dataset with size, bedrooms and age.
3. **Models:** scikit-learn LinearRegression and a PyTorch MLP.
4. **Evaluation:** compare test MAE/RMSE/R² where available.
5. **Observation:** record which model performed better and why you think it happened.

### Day 7 checkpoint

- Explain the complete regression workflow.
- Explain why the scaler is fitted on training data only.
- Compare both models using the same held-out test set.
- Record your results after running the code.

## Track B: AI Roadmap

### Review the Transformer pipeline

1. Text input is tokenised.
2. Tokens are mapped to IDs.
3. Token IDs become embeddings.
4. Positional information provides token-order context.
5. Self-attention creates Q, K and V and computes token relationships.
6. Multi-head attention combines several attention heads.
7. FFN transforms each token representation.
8. Residual connections and LayerNorm support stable information flow.
9. An output projection produces vocabulary logits.
10. Softmax converts logits into probabilities.
11. A decoding strategy selects the next token.

### Five-minute explanation practice

- Minute 1: tokens, IDs and embeddings.
- Minute 2: positional information and Q/K/V.
- Minute 3: self-attention and multi-head attention.
- Minute 4: FFN, residual connections and LayerNorm.
- Minute 5: logits, softmax and next-token selection.

### Suggested GitHub deliverables

- `day07_house_price_ml_dl.ipynb`
- `day07_transformer_revision.ipynb`
- A short README with your measured results and observations.

### AI checkpoint

Explain the entire Transformer flow aloud in five minutes, then push your notebook and README. Do not report results until you have actually run the notebook.