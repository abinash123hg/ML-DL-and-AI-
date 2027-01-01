# Day 03 — runnable code examples
# Source: ../days/day-03.md
# Run: python code/day-03.py

# Example 1
import numpy as np
import matplotlib.pyplot as plt

X = np.array([1., 2., 3., 4., 5.])
y = np.array([3., 5., 7., 9., 11.])

w, b = 0.0, 0.0
lr = 0.01
losses = []

for epoch in range(1000):
    pred = w * X + b
    error = pred - y
    loss = np.mean(error ** 2)
    dw = 2 * np.mean(error * X)
    db = 2 * np.mean(error)
    w -= lr * dw
    b -= lr * db
    losses.append(loss)

print("Weight:", w, "Bias:", b)
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.title("Gradient descent")
plt.show()


# Example 2
import torch
from torch import nn

torch.manual_seed(42)
X = torch.tensor([[1.], [2.], [3.], [4.], [5.]])
y = 2 * X + 1

class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = LinearModel()
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(1000):
    pred = model(X)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Weight:", model.linear.weight.item())
print("Bias:", model.linear.bias.item())


# Example 3
# One gradient-descent update for f(w) = (w - 3)^2
w = 0.0
learning_rate = 0.1
gradient = 2 * (w - 3)
w = w - learning_rate * gradient
print(w)  # 0.6