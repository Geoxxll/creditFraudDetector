from typing import Tuple, Dict
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def train_val_test_split_stratified(
        X_df: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42
):
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, 
        y, 
        test_size=test_size, 
        stratify=y, 
        random_state=random_state)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=val_size,
        stratify=y_train, # the function ensures that the ratio of classes in y_train is preserved in both the y_train and y_val subsets, so as X_val.
        random_state=random_state
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def standardize_columns_by_fit(
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        X_test: pd.DataFrame,
        cols_to_scale = ("Amount", "Time")
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, StandardScaler]]:
    """
    bring all features to a similar scale
    """
    scalers: Dict[str, StandardScaler] = {}
    X_train_s = X_train.copy()
    X_val_s = X_val.copy()
    X_test_s = X_test.copy()

    for col in cols_to_scale:
        if col in X_train.columns:
            scaler = StandardScaler()
            X_train_s[col] = scaler.fit_transform(X_train[[col]]) # [[col]] return a pd.DataFrame which is what fit_transform expected.
            X_val_s[col] = scaler.transform(X_val[[col]])
            X_test_s[col] = scaler.transform(X_test[[col]])
            scalers[col] = scaler
    return X_train_s, X_val_s, X_test_s, scalers

def to_tensors(X_train, X_val, X_test, y_train, y_val, y_test):
    X_train_t = torch.tensor(X_train.values, dtype=torch.float32)
    X_val_t   = torch.tensor(X_val.values, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test.values, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32)
    y_val_t   = torch.tensor(y_val.values, dtype=torch.float32)
    y_test_t  = torch.tensor(y_test.values, dtype=torch.float32)
    return X_train_t, X_val_t, X_test_t, y_train_t, y_val_t, y_test_t

def compute_pos_weight(y_train_t: torch.Tensor) -> torch.Tensor:
    """
    The Python function compute_pos_weight calculates the weight for the positive class 
    to be used in a binary cross-entropy loss function, like PyTorch's BCEWithLogitsLoss, 
    for handling imbalanced datasets.

    The main goal is to prevent a model from being biased toward the majority class (the negative class) 
    by giving more importance to the minority class (the positive class) during training.
    """
    n_pos = y_train_t.sum()
    n_neg = y_train_t.numel() - n_pos

    # Computes the ratio of negative examples to positive examples. 
    # This ratio determines how much the loss for positive examples is scaled up.
    pw = (n_neg / (n_pos + 1e-8)).clamp(min=1.0)
    return pw