# Logistic Regression with PyTorch (Kaggle credit fraud Dataset)

This project implements Logistic Regression using PyTorch:

- Train/validation/test split
- Handled class imbalance using pos_weight with BCE
- Batch gradient descent with SGD
- Visualization of training loss and predictions curve

## Run

```bash
python src/train_torch.py
```

## Next possible improvements:

- Refine evaluation metrics
- Upgrade model to MLP and DNN
- Experiment with sampling techniques (SMOTE, undersampling, weighted sampler).
