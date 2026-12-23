import pandas as pd
from sklearn.datasets import fetch_california_housing


def prepare_dataset():

    print("Downloading housing dataset...")

    housing = fetch_california_housing(as_frame=True)

    df = housing.frame

    print("\nDataset downloaded successfully!")

    print("\nFirst five rows:")
    print(df.head())

    print("\nDataset information:")
    print(df.info())

    print("\nChecking missing values:")
    print(df.isnull().sum())

    df.to_csv("housing.csv", index=False)

    print("\nDataset saved as housing.csv")

    print("\nTotal records:", len(df))
    print("Total columns:", len(df.columns))


if __name__ == "__main__":
    prepare_dataset()