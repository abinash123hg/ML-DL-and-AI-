# Day 2 — EDA and Neural Network Basics

## Track A: 45-Day ML + DL Plan

### ML: Exploratory Data Analysis (EDA)

EDA means examining data before modelling. Check data types, missing values, summary statistics, distributions and relationships.

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame

print(df.head())
print(df.describe())
print(df.isnull().sum())

sns.set_theme()
df.hist(figsize=(10, 7))
plt.tight_layout()
plt.show()

sns.pairplot(df, hue="target")
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Iris feature correlation")
plt.tight_layout()
plt.show()
```

- Histogram: shows the distribution of one numerical feature.
- Pairplot: compares pairs of features.
- Correlation heatmap: visualises linear correlation values.

### DL: Derivative, chain rule and autograd

A derivative describes how a function changes as its input changes. The chain rule calculates derivatives of composed functions.

For `y = (2x + 1)^2`, the derivative is `dy/dx = 4(2x + 1)`.

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = (2 * x + 1) ** 2
y.backward()

print("Autograd gradient:", x.grad.item())
# Expected: 20.0
```

By hand: `dy/dx = 4(2x+1)`; at `x=2`, the gradient is `20`.

### Day 2 checkpoint

Calculate the derivative by hand and confirm it matches `x.grad`. Explain what a histogram and a correlation heatmap show.

## Track B: AI Roadmap

### Perceptron and MLP

A perceptron is a basic artificial neuron. It takes inputs, multiplies them by weights, adds a bias and applies an activation function. An MLP (multi-layer perceptron) stacks layers of neurons.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([1.0, 2.0])
w = np.array([0.5, -0.25])
b = 0.1

z = x @ w + b
print("Neuron output:", sigmoid(z))
```

### AI checkpoint

Identify the inputs, weights, bias and activation in the example. Explain why an MLP has more than one layer.