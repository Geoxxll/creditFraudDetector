from pathlib import Path
import pandas as pd

def load_creditcard_df(csv_path: str="../data/creditcard.csv"):
    """
    Load Kaggle credit fraud dataset
    return:
        X_df(DataFrame),
        y,
        feature_names -> list[str]
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please download to data/creditcard.csv")
    df = pd.read_csv(path)
    if "Class" not in df.columns:
        raise ValueError("Dataset must contain 'Class' column as the label.")
    y = df["Class"].astype(int)
    X_df = df.drop(columns=["Class"])
    feature_names = X_df.columns.tolist()
    return X_df, y, feature_names