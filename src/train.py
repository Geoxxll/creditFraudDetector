import torch
from torch import nn
from pathlib import Path
from data_loader import load_creditcard_df
from preprocess import (train_val_test_split_stratified, 
                        standardize_columns_by_fit, 
                        to_tensors, 
                        compute_pos_weight)
from torch.utils.data import DataLoader, TensorDataset
from model import LogisticRegression
from tqdm.auto import tqdm
from metrics import plot_loss
def main():
    # Hyperparameters
    BATCH_SIZE = 32
    EPOCHS = 15
    LR = 0.001
    THRESH = 0.5
    Path("../results").mkdir(exist_ok=True)

    # Get Data
    X_df, y, feature_names = load_creditcard_df()
    # print(f"Loaded data: X={X_df.shape}, y positives={y.sum()}")

    # Data split and standardize
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split_stratified(X_df=X_df,
                                                                                     y=y)
    # print(f"Type of X_train so far: {type(X_train)}")
    X_train_s, X_val_s, X_test_s, _ = standardize_columns_by_fit(X_train=X_train,
                                                                X_val=X_val,
                                                                X_test=X_test)
    X_train_t, X_val_t, X_test_t, y_train_t, y_val_t, y_test_t = to_tensors(X_train=X_train_s,
                                                                            X_val=X_val_s,
                                                                            X_test=X_test_s,
                                                                            y_train=y_train,
                                                                            y_val=y_val,
                                                                            y_test=y_test)
    # print(f"Type of X_train after passing ToTensors: {type(X_train_t)}")

    # Get DataLoader
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), 
                              batch_size=BATCH_SIZE, 
                              shuffle=True,
                              drop_last=False)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t),
                            batch_size=BATCH_SIZE,
                            shuffle=False,
                            drop_last=False)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t),
                            batch_size=BATCH_SIZE,
                            shuffle=False,
                            drop_last=False)
    
    # Setup model/loss/optim
    model = LogisticRegression(len(feature_names))
    pos_weight = compute_pos_weight(y_train_t=y_train_t) # N_neg / N_pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(params=model.parameters(),
                                 lr=LR)
    
    # Testing
    # print(f"The shape of X_train in loader: {next(iter(train_loader))[0].shape}")
    # test_tensor = torch.rand(size=(32, 30))
    # y_pred_test = model(test_tensor)
    # print(f"The shape of output from model: {y_pred_test.shape}")
    # print(f"The shape of y_train in loader: {next(iter(train_loader))[1].shape}")
    # if (y_pred_test.shape != next(iter(train_loader))[1].shape):
    #     print("Squeeze needed on label")


    # Training Loop
    print("Training begin....\n-----------------------------------")
    history = []
    test_history = []
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch, (X, y) in enumerate(tqdm(train_loader, desc=f"Training In Process: Epoch {epoch+1}/{EPOCHS}", leave=False)):
            # Forward pass
            y_logits = model(X).squeeze()
            # Calculate the loss
            loss = loss_fn(y_logits, y)
            total_loss += loss
            # optimizer zero grad
            optimizer.zero_grad()
            # loss backward
            loss.backward()
            # optimize step
            optimizer.step()
        train_loss = total_loss / len(train_loader)
        history.append(train_loss.detach().numpy())
        # print(f"Training in epoch: {epoch}/{EPOCHS} epochs with: Train Loss: {train_loss:.4f}")
    
        model.eval()
        with torch.inference_mode():
            total_test_loss = 0.0
            for (X, y) in test_loader:
                y_test_logits = model(X).squeeze()
                loss = loss_fn(y_test_logits, y)
                total_test_loss += loss
            test_loss = total_test_loss / len(test_loader)
            test_history.append(test_loss.detach().numpy())
        print(f"Training in epoch: {epoch}/{EPOCHS} epochs with: Train Loss: {history[-1]:.4f} | Test Loss: {test_loss:.4f}")

    # Visualize, Visualize
    plot_loss(history=history, test_history=test_history)

if __name__ == "__main__":
    main()