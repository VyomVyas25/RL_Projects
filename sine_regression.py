import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# --- Generate data ---
np.random.seed(42)
X = np.linspace(-2 * np.pi, 2 * np.pi, 1000).reshape(-1, 1)
y = np.sin(X) + np.random.normal(0, 0.1, X.shape)

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

# --- 3 layer network ---
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

loss_fn   = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# --- Live plot setup ---
plt.ion()
fig, ax = plt.subplots(figsize=(10, 5))

# --- Training ---
for epoch in range(5000):
    pred = model(X_tensor)
    loss = loss_fn(pred, y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Update plot every 50 epochs
    if epoch % 50 == 0:
        ax.clear()
        with torch.no_grad():
            predicted = model(X_tensor).numpy()

        ax.plot(X, y,         color='gray', alpha=0.4, label='Actual + noise')
        ax.plot(X, np.sin(X), color='blue', linewidth=2, label='True sin(x)')
        ax.plot(X, predicted, color='red',  linewidth=2, label='Predicted')
        ax.set_title(f'Epoch {epoch}  |  Loss: {loss.item():.4f}')
        ax.legend()
        plt.pause(0.01)

plt.ioff()
plt.savefig('sine_plot.png')
plt.show()
print("Done! Plot saved as sine_plot.png")