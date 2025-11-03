from sklearn.datasets import make_moons
import numpy as np
import pandas as pd
import os


def create_moons_dataset(file_path: str, n_samples: int, noise: float) -> None:

    if os.path.exists(file_path):
        os.remove(file_path)

    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    y = np.where(y == 0, -1, 1)

    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "y": y})
    df.to_csv(file_path, index=False)


if __name__ == '__main__':
    create_moons_dataset('moons.csv', 500, 0.1)
