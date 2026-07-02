import torch
import torch.nn as nn

# XOR data
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]],         dtype=torch.float32)

# Network
model = nn.Sequential(
    nn.Linear(2, 4),
    nn.Sigmoid(),
    nn.Linear(4, 1)
)

# Loss and optimizer
loss_fn   = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

# Training
for epoch in range(300000):
    pred = model(X)
    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d}  |  Loss: {loss.item():.4f}")

# Results
print("\n--- Final Predictions ---")
with torch.no_grad():
    preds = model(X)
    for i in range(4):
        print(f"Input: {X[i].tolist()}  ->  Predicted: {preds[i].item():.4f}  |  Expected: {y[i].item():.0f}")