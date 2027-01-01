# Day 07 — runnable code examples
# Source: ../days/day-07.md
# Run: python code/day-07.py

# Example 1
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


# Example 2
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