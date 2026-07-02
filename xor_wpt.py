import numpy as np

# XOR data
X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float32)
y = np.array([[0],[1],[1],[0]],         dtype=np.float32)
    
# --- Activation Functions ---
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

# --- MSE Loss ---
def mse_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

def mse_derivative(y_pred, y_true):
    return 2 * (y_pred - y_true) / y_true.shape[0]

# --- Initialize weights and biases ---
np.random.seed(42)
W1 = np.random.randn(2, 4) * 0.1   # 2 inputs  → 4 hidden neurons
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * 0.1   # 4 hidden  → 1 output
b2 = np.zeros((1, 1))

lr = 0.5

# --- Training ---
for epoch in range(30000):

    # --- Forward pass ---
    z1   = X @ W1 + b1          # (4,2) x (2,4) = (4,4)
    a1   = sigmoid(z1)          # hidden layer output
    z2   = a1 @ W2 + b2         # (4,4) x (4,1) = (4,1)
    pred = sigmoid(z2)                   # no activation at output
    
    
    loss = mse_loss(pred, y)

    # --- Backward pass ---
    d_pred = mse_derivative(pred, y)   # dL/dz2

    dW2 = a1.T @ d_pred                # (4,4).T x (4,1) = (4,1)
    db2 = np.sum(d_pred, axis=0)

    d_a1 = d_pred @ W2.T               # (4,1) x (1,4) = (4,4)
    d_z1 = d_a1 * sigmoid_derivative(z1)

    dW1 = X.T @ d_z1                   # (2,4).T x (4,4) = (2,4)
    db1 = np.sum(d_z1, axis=0)

    # --- Update weights ---
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d}  |  Loss: {loss:.4f}")

# --- Results ---
print("\n--- Final Predictions ---")
z1   = X @ W1 + b1
a1   = sigmoid(z1)
pred = sigmoid(a1 @ W2 + b2)    

for i in range(4):
    print(f"Input: {X[i].tolist()}  ->  Predicted: {pred[i][0]:.4f}  |  Expected: {y[i][0]:.0f}")