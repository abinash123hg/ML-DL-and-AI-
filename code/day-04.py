# Day 04 — runnable code examples
# Source: ../days/day-04.md
# Run: python code/day-04.py

# Example 1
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


# Example 2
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