# Task 3: Feedforward Neural Network (Multi-Layer Perceptron): CIFAR-10 

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# Device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Data 
transform = transforms.Compose([
    transforms.ToTensor(),                          # (3,32,32) in [0,1]
    transforms.Normalize((0.5, 0.5, 0.5),           # common CIFAR normalization
                         (0.5, 0.5, 0.5))
])

train_set = torchvision.datasets.CIFAR10(root="./data", train=True,
                                         download=True, transform=transform)
test_set  = torchvision.datasets.CIFAR10(root="./data", train=False,
                                         download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_set,  batch_size=256, shuffle=False, num_workers=2)

# 3-layer MLP
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()                 # (B,3,32,32) -> (B,3072)
        self.net = nn.Sequential(
            nn.Linear(3 * 32 * 32, 512),            # input -> 512
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),                    # 512 -> 256
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 10)                      # 256 -> 10 logits
        )

    def forward(self, x):
        return self.net(self.flatten(x))

model = MLP().to(device)

# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train
n_epochs = 10
for epoch in range(n_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = logits.max(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    train_loss = running_loss / total
    train_acc  = 100.0 * correct / total
    print(f"Epoch {epoch+1:2d}/{n_epochs} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")

# Evaluate 
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        _, preds = logits.max(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

test_acc = 100.0 * correct / total
print(f"\nFinal Test Accuracy: {test_acc:.2f}%")