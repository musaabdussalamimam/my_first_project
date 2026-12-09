#Task 1: Linear Regression: Housing Price Prediction

import torch
import torch.nn as nn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Load & Split 
data = fetch_california_housing()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Preprocess
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit ONLY on train
X_test  = scaler.transform(X_test)        # no leakage

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)  # (N,1)
y_test  = torch.tensor(y_test,  dtype=torch.float32).reshape(-1, 1)

#Define Model
class LinearRegression(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.linear(x)

model = LinearRegression(n_features=8)

# Train 
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

n_epochs = 200
for epoch in range(n_epochs):
    model.train()
    optimizer.zero_grad()
    preds = model(X_train)
    loss = criterion(preds, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:3d}/{n_epochs} | Train MSE: {loss.item():.4f}")

# Evaluate
model.eval()
with torch.no_grad():
    test_preds = model(X_test)
    test_mse = criterion(test_preds, y_test).item()

print(f"\\nFinal Test MSE: {test_mse:.4f}")

