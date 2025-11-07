import pandas as pd
import numpy as np
from dataset_load import create_moons_dataset


def read_dataset(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    y_unique_values = len(df['y'].unique())
    if y_unique_values != 2:
        raise Exception(f'Expected 2 categories in y, got {y_unique_values}')

    return df.dropna()


def strat_train_val_test_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> tuple:
    pos = df[df["y"] == 1]
    neg = df[df["y"] == -1]

    def split_class(df2: pd.DataFrame):
        train = df2.sample(frac=train_frac, random_state=42)
        df_rest = df2.drop(train.index)
        val = df_rest.sample(frac=val_frac / (1 - train_frac), random_state=42)
        test = df_rest.drop(val.index)
        return train, val, test

    pos_train, pos_val, pos_test = split_class(pos)
    neg_train, neg_val, neg_test = split_class(neg)

    train = pd.concat([pos_train, neg_train]).sample(frac=1, random_state=42).reset_index(drop=True)
    val = pd.concat([pos_val, neg_val]).sample(frac=1, random_state=42).reset_index(drop=True)
    test = pd.concat([pos_test, neg_test]).sample(frac=1, random_state=42).reset_index(drop=True)

    return train, val, test


def z_standardization(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> tuple:
    mu = train.mean()
    sigma = train.std()

    scaled_train = (train - mu) / sigma
    scaled_val = (val - mu) / sigma
    scaled_test = (val - mu) / sigma

    return scaled_train, scaled_val, scaled_test


def split_to_xy(df: pd.DataFrame) -> tuple:
    x = df.drop(columns=['y'])
    y = df['y']

    return x, y


def add_bias(x: pd.DataFrame) -> pd.DataFrame:
    return x.assign(b=1)


print(read_dataset('moons.csv'))
