import numpy as np
import pandas as pd


def linear_svm(x: pd.DataFrame, y: pd.DataFrame, epochs: int, c: float, lr: int):
    x = x.to_numpy()
    y = y.to_numpy().reshape(-1, 1)

    n_samples, n_features = x.shape
    w = np.zeros((n_features, 1))

    for epoch in range(epochs):
        grad = np.zeros_like(w)

        for i in range(n_samples):
            xi = x[i].reshape(-1, 1)
            yi = y[i]

            margin = yi * (w.T @ xi)

            if margin >= 1:
                grad += w
            else:
                grad += w - c * yi * xi

        grad /= n_samples
        w -= lr * grad

    return w
