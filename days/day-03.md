# Day 3 — Linear Regression and Learning

## Track A: 45-Day ML + DL Plan

### ML: Linear regression and gradient descent

Linear regression predicts a continuous value using a line:

`prediction = wx + b`

Mean squared error (MSE) measures the average squared prediction error. Gradient descent updates parameters in the direction that reduces the loss.

```python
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
```

### DL: nn.Module and training loop

PyTorch models commonly inherit from `nn.Module`. The training loop performs a forward pass, calculates loss, clears old gradients, backpropagates and updates parameters.

```python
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
```

### Day 3 checkpoint

Compare the NumPy and PyTorch learned weights and biases. They should be close, but exact values depend on the learning rate, initialisation and number of epochs.

## Track B: AI Roadmap

### Loss, derivatives and gradient descent

A model makes predictions; a loss function measures how wrong they are. Gradients indicate how each parameter affects the loss. Gradient descent uses those gradients to update parameters.

```python
# One gradient-descent update for f(w) = (w - 3)^2
w = 0.0
learning_rate = 0.1
gradient = 2 * (w - 3)
w = w - learning_rate * gradient
print(w)  # 0.6
```

### AI checkpoint

Explain why the gradient is used in a parameter update and what may happen if the learning rate is too large.