# Day 01 — runnable code examples
# Source: ../days/day-01.md
# Run: python code/day-01.py

# Example 1
import numpy as np
import pandas as pd

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("Dot product:", np.dot(a, b))

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("Matrix product:\n", A @ B)

df = pd.DataFrame({"hours": [2, 3, 4], "score": [60, 72, 85]})
print(df.head())
print(df.info())
print(df.isnull().sum())


# Example 2
import torch

x = torch.tensor([[1., 2.], [3., 4.]])
print(x)
print("Shape:", x.shape)
print("Reshaped:", x.reshape(4))
print("Ones:", torch.ones((2, 3)))
print("Column sums:", x.sum(dim=0))


# Example 3
import numpy as np

X = np.array([[1.0], [2.0], [3.0]])
w = np.array([2.0])
b = 1.0

predictions = X @ w + b
print(predictions)  # [3., 5., 7.]