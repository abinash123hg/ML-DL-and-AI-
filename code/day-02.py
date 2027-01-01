# Day 02 — runnable code examples
# Source: ../days/day-02.md
# Run: python code/day-02.py

# Example 1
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


# Example 2
import torch

x = torch.tensor(2.0, requires_grad=True)
y = (2 * x + 1) ** 2
y.backward()

print("Autograd gradient:", x.grad.item())
# Expected: 20.0


# Example 3
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([1.0, 2.0])
w = np.array([0.5, -0.25])
b = 0.1

z = x @ w + b
print("Neuron output:", sigmoid(z))