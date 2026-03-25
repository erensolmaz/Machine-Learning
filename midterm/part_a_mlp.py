"""
Part A: MLP (Multi-Layer Perceptron) Neural Network for Regression
===================================================================
House price prediction using backpropagation and SGD.
Only numpy and pandas are used for the MLP implementation.
sklearn.metrics is used only for performance score calculations.

Author: Eren Solmaz
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import copy

# ========================
# Set random seed for reproducibility
# ========================
np.random.seed(42)

# ========================
# Hyperparameters
# ========================
HIDDEN_LAYERS = [16, 8]          # Number of neurons in each hidden layer
ACTIVATION_HIDDEN = "relu"       # Activation function for hidden layers
ACTIVATION_OUTPUT = "linear"     # Activation function for output layer
LEARNING_RATE = 0.01             # Initial learning rate
MOMENTUM = 0.9                   # Momentum value
EPOCHS = 5000                    # Maximum number of epochs
BATCH_SIZE = 1                   # Batch size (1 = Stochastic Gradient Descent)
EARLY_STOP_PATIENCE = 500        # Stop if no improvement for this many epochs
MIN_DELTA = 1e-8                 # Minimum change in loss to qualify as improvement


# ====================================================
# Activation Functions and Derivatives (from scratch)
# ====================================================
def relu(x):
    """ReLU activation function."""
    return np.maximum(0, x)

def relu_derivative(x):
    """Derivative of ReLU activation function."""
    return (x > 0).astype(float)

def linear(x):
    """Linear (identity) activation function."""
    return x

def linear_derivative(x):
    """Derivative of linear activation function."""
    return np.ones_like(x)

def get_activation(name):
    """Return activation function and its derivative by name."""
    if name == "relu":
        return relu, relu_derivative
    elif name == "linear":
        return linear, linear_derivative
    else:
        raise ValueError(f"Unknown activation function: {name}")


# ====================================================
# Data Loading and Normalization
# ====================================================
def load_data(train_path, test_path):
    """Load train and test data from Excel files."""
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)
    
    # Separate features and target
    feature_cols = train_df.columns[:-1].tolist()
    target_col = train_df.columns[-1]
    
    X_train = train_df[feature_cols].values.astype(float)
    y_train = train_df[target_col].values.astype(float).reshape(-1, 1)
    X_test = test_df[feature_cols].values.astype(float)
    y_test = test_df[target_col].values.astype(float).reshape(-1, 1)
    
    return X_train, y_train, X_test, y_test, feature_cols, target_col

def normalize(X_train, X_test, y_train, y_test):
    """
    Min-Max normalization to [0, 1] range.
    Returns normalized data and normalization parameters.
    """
    # Feature normalization
    X_min = X_train.min(axis=0)
    X_max = X_train.max(axis=0)
    X_range = X_max - X_min
    X_range[X_range == 0] = 1  # Avoid division by zero
    
    X_train_norm = (X_train - X_min) / X_range
    X_test_norm = (X_test - X_min) / X_range
    
    # Target normalization
    y_min = y_train.min()
    y_max = y_train.max()
    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1
    
    y_train_norm = (y_train - y_min) / y_range
    y_test_norm = (y_test - y_min) / y_range
    
    norm_params = {
        'X_min': X_min, 'X_max': X_max, 'X_range': X_range,
        'y_min': y_min, 'y_max': y_max, 'y_range': y_range
    }
    
    return X_train_norm, X_test_norm, y_train_norm, y_test_norm, norm_params

def denormalize_y(y_norm, norm_params):
    """Denormalize target values back to original scale."""
    return y_norm * norm_params['y_range'] + norm_params['y_min']


# ====================================================
# MLP Neural Network Class
# ====================================================
class MLP:
    """
    Multi-Layer Perceptron Neural Network for Regression.
    Implements forward propagation, backpropagation, and SGD with momentum.
    """
    
    def __init__(self, layer_sizes, hidden_activation='relu', output_activation='linear',
                 learning_rate=0.01, momentum=0.9):
        """
        Initialize the MLP.
        
        Parameters:
        -----------
        layer_sizes : list of int
            Number of neurons in each layer (including input and output).
            Example: [3, 16, 8, 1] for 3 inputs, 2 hidden layers (16, 8), 1 output.
        hidden_activation : str
            Activation function for hidden layers ('relu').
        output_activation : str
            Activation function for output layer ('linear').
        learning_rate : float
            Learning rate for SGD.
        momentum : float
            Momentum coefficient.
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.learning_rate = learning_rate
        self.initial_learning_rate = learning_rate
        self.momentum = momentum
        
        # Store activation functions
        self.hidden_act, self.hidden_act_deriv = get_activation(hidden_activation)
        self.output_act, self.output_act_deriv = get_activation(output_activation)
        
        # Initialize weights and biases using He initialization for ReLU
        self.weights = []
        self.biases = []
        for i in range(self.num_layers - 1):
            # He initialization: std = sqrt(2 / fan_in)
            std = np.sqrt(2.0 / layer_sizes[i])
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * std
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)
        
        # Initialize velocity for momentum
        self.vel_w = [np.zeros_like(w) for w in self.weights]
        self.vel_b = [np.zeros_like(b) for b in self.biases]
        
        # Best weights storage for checkpoint
        self.best_weights = None
        self.best_biases = None
    
    def forward(self, X):
        """
        Forward propagation through the network.
        Returns activations and pre-activation values (z) for each layer.
        """
        activations = [X]
        z_values = [None]  # No z for input layer
        
        for i in range(self.num_layers - 1):
            z = activations[-1] @ self.weights[i] + self.biases[i]
            z_values.append(z)
            
            # Apply activation function
            if i < self.num_layers - 2:
                # Hidden layer
                a = self.hidden_act(z)
            else:
                # Output layer
                a = self.output_act(z)
            
            activations.append(a)
        
        return activations, z_values
    
    def backward(self, activations, z_values, y_true):
        """
        Backpropagation to compute gradients.
        Uses MSE loss: L = (1/n) * sum((y_pred - y_true)^2)
        """
        m = y_true.shape[0]
        num_weight_layers = self.num_layers - 1
        
        # Gradient storage
        dW = [None] * num_weight_layers
        dB = [None] * num_weight_layers
        
        # Output layer error
        # dL/dy_pred = 2/m * (y_pred - y_true), combined with output activation derivative
        delta = (2.0 / m) * (activations[-1] - y_true) * self.output_act_deriv(z_values[-1])
        
        dW[-1] = activations[-2].T @ delta / m
        dB[-1] = np.sum(delta, axis=0, keepdims=True) / m
        
        # Hidden layers (backpropagate)
        for i in range(num_weight_layers - 2, -1, -1):
            delta = (delta @ self.weights[i + 1].T) * self.hidden_act_deriv(z_values[i + 1])
            dW[i] = activations[i].T @ delta / m
            dB[i] = np.sum(delta, axis=0, keepdims=True) / m
        
        return dW, dB
    
    def update_weights(self, dW, dB):
        """Update weights and biases using SGD with momentum."""
        for i in range(len(self.weights)):
            self.vel_w[i] = self.momentum * self.vel_w[i] - self.learning_rate * dW[i]
            self.vel_b[i] = self.momentum * self.vel_b[i] - self.learning_rate * dB[i]
            
            self.weights[i] += self.vel_w[i]
            self.biases[i] += self.vel_b[i]
    
    def save_best_weights(self):
        """Save a deep copy of the current weights as the best checkpoint."""
        self.best_weights = [w.copy() for w in self.weights]
        self.best_biases = [b.copy() for b in self.biases]
    
    def restore_best_weights(self):
        """Restore the best weights from checkpoint."""
        if self.best_weights is not None:
            self.weights = [w.copy() for w in self.best_weights]
            self.biases = [b.copy() for b in self.best_biases]
    
    def compute_loss(self, y_pred, y_true):
        """Compute Mean Squared Error loss."""
        return np.mean((y_pred - y_true) ** 2)
    
    def train(self, X_train, y_train, epochs=5000, batch_size=1,
              early_stop_patience=500, min_delta=1e-8, verbose=True):
        """
        Train the MLP using SGD with optional mini-batches.
        Saves the best weights during training and restores them at the end.
        
        Parameters:
        -----------
        X_train : numpy array of shape (n_samples, n_features)
        y_train : numpy array of shape (n_samples, 1)
        epochs : int, maximum number of training epochs
        batch_size : int, batch size for SGD (1 = stochastic)
        early_stop_patience : int, stop if no improvement for this many epochs
        min_delta : float, minimum improvement to reset patience
        verbose : bool, whether to print training progress
        """
        n_samples = X_train.shape[0]
        best_loss = float('inf')
        patience_counter = 0
        training_history = []
        
        for epoch in range(epochs):
            # Shuffle training data
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            # Mini-batch training
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                # Forward pass
                activations, z_values = self.forward(X_batch)
                
                # Backward pass
                dW, dB = self.backward(activations, z_values, y_batch)
                
                # Update weights
                self.update_weights(dW, dB)
            
            # Compute epoch loss on full training set
            activations_full, _ = self.forward(X_train)
            epoch_loss = self.compute_loss(activations_full[-1], y_train)
            training_history.append(epoch_loss)
            
            # Save best weights and early stopping check
            if epoch_loss < best_loss - min_delta:
                best_loss = epoch_loss
                self.save_best_weights()
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= early_stop_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}, best loss: {best_loss:.8f}")
                break
            
            # Print progress every 200 epochs
            if verbose and (epoch + 1) % 200 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.8f}, Best: {best_loss:.8f}")
        
        # Restore best weights
        self.restore_best_weights()
        
        if verbose:
            print(f"\nTraining complete. Final epoch: {epoch + 1}")
            print(f"Best loss achieved: {best_loss:.8f}")
            # Verify restored weights
            activations_final, _ = self.forward(X_train)
            final_loss = self.compute_loss(activations_final[-1], y_train)
            print(f"Loss with restored best weights: {final_loss:.8f}")
        
        return training_history
    
    def predict(self, X):
        """Make predictions using forward propagation."""
        activations, _ = self.forward(X)
        return activations[-1]
    
    def get_weights_biases_str(self):
        """Return a formatted string of all weights and biases."""
        result = []
        for i in range(len(self.weights)):
            result.append(f"\n--- Layer {i + 1} (from {self.layer_sizes[i]} to {self.layer_sizes[i + 1]} neurons) ---")
            result.append(f"Weights (shape {self.weights[i].shape}):")
            result.append(str(self.weights[i]))
            result.append(f"Biases (shape {self.biases[i].shape}):")
            result.append(str(self.biases[i]))
        return '\n'.join(result)


# ====================================================
# Performance Metrics Calculation
# ====================================================
def calculate_metrics(y_true, y_pred, label=""):
    """Calculate and return MAE, MSE, RMSE, R² metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    metrics_str = f"{label} Results:\n"
    metrics_str += f"  MAE:  {mae:.4f}\n"
    metrics_str += f"  MSE:  {mse:.4f}\n"
    metrics_str += f"  RMSE: {rmse:.4f}\n"
    metrics_str += f"  R²:   {r2:.4f}\n"
    
    return metrics_str, mae, mse, rmse, r2


# ====================================================
# Main Execution
# ====================================================
def main():
    print("=" * 60)
    print("Part A: MLP Neural Network for House Price Prediction")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1] Loading data...")
    X_train, y_train, X_test, y_test, feature_cols, target_col = load_data(
        'midtermProject-part1-train.xlsx',
        'midtermProject-part1-test.xlsx'
    )
    print(f"  Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"  Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"  Features: {feature_cols}")
    print(f"  Target: {target_col}")
    
    # 2. Normalize data
    print("\n[2] Normalizing data (Min-Max to [0, 1])...")
    X_train_norm, X_test_norm, y_train_norm, y_test_norm, norm_params = normalize(
        X_train, X_test, y_train, y_test
    )
    
    # 3. Build MLP
    print("\n[3] Building MLP...")
    input_size = X_train_norm.shape[1]
    output_size = 1
    layer_sizes = [input_size] + HIDDEN_LAYERS + [output_size]
    print(f"  Architecture: {layer_sizes}")
    
    mlp = MLP(
        layer_sizes=layer_sizes,
        hidden_activation=ACTIVATION_HIDDEN,
        output_activation=ACTIVATION_OUTPUT,
        learning_rate=LEARNING_RATE,
        momentum=MOMENTUM
    )
    
    # 4. Train
    print("\n[4] Training MLP...")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Momentum: {MOMENTUM}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE} (Stochastic Gradient Descent)")
    print(f"  Early Stop Patience: {EARLY_STOP_PATIENCE}")
    print()
    
    history = mlp.train(
        X_train_norm, y_train_norm,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        early_stop_patience=EARLY_STOP_PATIENCE,
        min_delta=MIN_DELTA,
        verbose=True
    )
    
    # 5. Predictions (denormalize back to original scale)
    print("\n[5] Computing predictions...")
    y_train_pred_norm = mlp.predict(X_train_norm)
    y_test_pred_norm = mlp.predict(X_test_norm)
    
    y_train_pred = denormalize_y(y_train_pred_norm, norm_params)
    y_test_pred = denormalize_y(y_test_pred_norm, norm_params)
    
    # 6. Performance Metrics
    print("\n[6] Performance Metrics:")
    train_metrics_str, *train_metrics = calculate_metrics(y_train, y_train_pred, "Train")
    test_metrics_str, *test_metrics = calculate_metrics(y_test, y_test_pred, "Test")
    print(train_metrics_str)
    print(test_metrics_str)
    
    # 7. Generate Report
    print("\n[7] Generating report...")
    report = []
    report.append("=" * 60)
    report.append("PART A: MLP NEURAL NETWORK - REPORT")
    report.append("=" * 60)
    
    report.append("\n" + "-" * 40)
    report.append("PERFORMANCE SCORES")
    report.append("-" * 40)
    report.append(train_metrics_str)
    report.append(test_metrics_str)
    
    report.append("\n" + "-" * 40)
    report.append("ANN PARAMETERS")
    report.append("-" * 40)
    report.append(f"1. Number of hidden layers: {len(HIDDEN_LAYERS)}")
    report.append(f"   Nodes in each hidden layer: {HIDDEN_LAYERS}")
    report.append(f"   Full architecture (input -> hidden -> output): {layer_sizes}")
    report.append(f"2. Activation functions:")
    report.append(f"   Hidden layers: {ACTIVATION_HIDDEN}")
    report.append(f"   Output layer: {ACTIVATION_OUTPUT}")
    report.append(f"3. Initial learning rate: {LEARNING_RATE}")
    report.append(f"4. Momentum value: {MOMENTUM}")
    report.append(f"5. Training stopping criteria:")
    report.append(f"   Maximum epochs: {EPOCHS}")
    report.append(f"   Early stopping patience: {EARLY_STOP_PATIENCE} epochs")
    report.append(f"   Minimum delta for improvement: {MIN_DELTA}")
    report.append(f"   Batch size: {BATCH_SIZE} (Stochastic Gradient Descent)")
    report.append(f"   Actual epochs trained: {len(history)}")
    
    report.append("\n" + "-" * 40)
    report.append("NORMALIZATION PARAMETERS")
    report.append("-" * 40)
    report.append(f"Method: Min-Max Normalization [0, 1]")
    report.append(f"Feature Min values: {norm_params['X_min']}")
    report.append(f"Feature Max values: {norm_params['X_max']}")
    report.append(f"Target Min value: {norm_params['y_min']}")
    report.append(f"Target Max value: {norm_params['y_max']}")
    
    report.append("\n" + "-" * 40)
    report.append("FINAL WEIGHTS AND BIASES")
    report.append("-" * 40)
    report.append(mlp.get_weights_biases_str())
    
    report_text = '\n'.join(report)
    
    # Save report
    with open('report_part_a.txt', 'w') as f:
        f.write(report_text)
    
    print("  Report saved to 'report_part_a.txt'")
    print("\n" + "=" * 60)
    print("Part A Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
