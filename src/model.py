import torch.nn as nn

class LogisticRegression(nn.Module):
    def __init__(self, input_shape:int):
        super().__init__()
        self.linear = nn.Linear(in_features=input_shape,
                                out_features=1)
    def forward(self, X):
        return self.linear(X)
        