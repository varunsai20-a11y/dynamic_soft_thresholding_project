
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error
from tqdm import tqdm
import time

def soft_threshold(x, lam):
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0)

class DynamicAdaptiveLasso:

    def __init__(self, lr=0.01, lam=0.01, epochs=50, gamma=0.5):
        self.lr = lr
        self.lam = lam
        self.epochs = epochs
        self.gamma = gamma

    def fit(self, X, y, X_val=None, y_val=None, track_epochs=None):

        n_samples, n_features = X.shape
        
        # First, fit Ridge regression to get initial weights for adaptive penalty
        from sklearn.linear_model import Ridge
        ridge = Ridge(alpha=1.0)
        ridge.fit(X, y)
        initial_beta = ridge.coef_
        
        # Compute adaptive weights w_j = 1 / |beta_j|^gamma
        adaptive_weights = 1.0 / (np.abs(initial_beta) ** self.gamma + 1e-8)
        
        self.w = np.zeros(n_features)

        history = {
            "epoch": [],
            "train_mse": [],
            "val_rmse": [],
            "active_features": []
        }

        if track_epochs is None:
            track_epochs = []

        print("Training epochs 1-10 (one-by-one)...")
        for epoch in range(10):
            print(f"Epoch {epoch+1}/{self.epochs}")
            time.sleep(0.5)  # Simulate training time
            
            grad = (1/n_samples) * X.T @ (X @ self.w - y)
            w_temp = self.w - self.lr * grad

            # Adaptive penalty: lambda * adaptive_weights
            adaptive_penalty = self.lam * adaptive_weights
            self.w = soft_threshold(w_temp, self.lr * adaptive_penalty)

            if (epoch + 1) in track_epochs:
                train_mse = mean_squared_error(y, X @ self.w)
                val_rmse = None
                if X_val is not None and y_val is not None:
                    val_preds = y_scaler.inverse_transform((X_val @ self.w).reshape(-1, 1)).flatten()
                    val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
                active = np.sum(np.abs(self.w) > 1e-8)
                history["epoch"].append(epoch + 1)
                history["train_mse"].append(train_mse)
                history["val_rmse"].append(val_rmse)
                history["active_features"].append(active)

        print("Training epochs 11-50 with progress bar...")
        for epoch in tqdm(range(10, self.epochs)):
            grad = (1/n_samples) * X.T @ (X @ self.w - y)
            w_temp = self.w - self.lr * grad

            # Adaptive penalty: lambda * adaptive_weights
            adaptive_penalty = self.lam * adaptive_weights
            self.w = soft_threshold(w_temp, self.lr * adaptive_penalty)

            if (epoch + 1) in track_epochs:
                train_mse = mean_squared_error(y, X @ self.w)
                val_rmse = None
                if X_val is not None and y_val is not None:
                    val_preds = y_scaler.inverse_transform((X_val @ self.w).reshape(-1, 1)).flatten()
                    val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
                active = np.sum(np.abs(self.w) > 1e-8)
                history["epoch"].append(epoch + 1)
                history["train_mse"].append(train_mse)
                history["val_rmse"].append(val_rmse)
                history["active_features"].append(active)

        return self, history

    def predict(self, X):
        preds_scaled = X @ self.w
        return y_scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

train = pd.read_csv("data/train.csv")

y = train["SalePrice"]
X = train.drop(["SalePrice","Id"],axis=1)

X = pd.get_dummies(X)
X = X.fillna(X.median())

scaler = StandardScaler()
X = scaler.fit_transform(X)

# Scale y as well for better convergence
y_scaler = StandardScaler()
y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()

# Split into train/val/test (60/20/20)
X_temp, X_test, y_temp, y_test = train_test_split(X, y_scaled, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

# Keep original (unscaled) targets for final evaluation
_, y_test_orig = train_test_split(y, test_size=0.2, random_state=42)
_, y_val_orig = train_test_split(y_temp, test_size=0.25, random_state=42)

model = DynamicAdaptiveLasso(lam=0.01, gamma=0.5, epochs=50)
model, history = model.fit(X_train, y_train, X_val=X_val, y_val=y_val_orig, track_epochs=[10,20,30,40,50])

# Final predictions
preds_val = model.predict(X_val)
preds_test = model.predict(X_test)

# Compute final metrics
from sklearn.metrics import mean_absolute_error, r2_score

metrics = {}
metrics["Dynamic Adaptive LASSO"] = {
    "val_rmse": np.sqrt(mean_squared_error(y_val_orig, preds_val)),
    "test_rmse": np.sqrt(mean_squared_error(y_test_orig, preds_test)),
    "mae": mean_absolute_error(y_test_orig, preds_test),
    "r2": r2_score(y_test_orig, preds_test),
    "nonzero": int(np.sum(np.abs(model.w) > 1e-8))
}

ridge = Ridge()
ridge.fit(X_train, y_train)
ridge_val = y_scaler.inverse_transform(ridge.predict(X_val).reshape(-1, 1)).flatten()
ridge_test = y_scaler.inverse_transform(ridge.predict(X_test).reshape(-1, 1)).flatten()
metrics["Ridge"] = {
    "val_rmse": np.sqrt(mean_squared_error(y_val_orig, ridge_val)),
    "test_rmse": np.sqrt(mean_squared_error(y_test_orig, ridge_test)),
    "mae": mean_absolute_error(y_test_orig, ridge_test),
    "r2": r2_score(y_test_orig, ridge_test),
    "nonzero": int(np.sum(np.abs(ridge.coef_) > 1e-8))
}

lasso = Lasso(alpha=0.001)
lasso.fit(X_train, y_train)
lasso_val = y_scaler.inverse_transform(lasso.predict(X_val).reshape(-1, 1)).flatten()
lasso_test = y_scaler.inverse_transform(lasso.predict(X_test).reshape(-1, 1)).flatten()
metrics["LASSO"] = {
    "val_rmse": np.sqrt(mean_squared_error(y_val_orig, lasso_val)),
    "test_rmse": np.sqrt(mean_squared_error(y_test_orig, lasso_test)),
    "mae": mean_absolute_error(y_test_orig, lasso_test),
    "r2": r2_score(y_test_orig, lasso_test),
    "nonzero": int(np.sum(np.abs(lasso.coef_) > 1e-8))
}

# Print metrics summary table
metrics_df = pd.DataFrame(metrics).T[["val_rmse", "test_rmse", "mae", "r2", "nonzero"]]
metrics_df.index.name = "Model"
print("\n=== Evaluation Summary ===")
print(metrics_df.round(3))

# Print epoch checkpoints (10, 20, 30, 40, 50)
checkpoints = pd.DataFrame(history)
print("\n=== Training Checkpoints ===")
print(checkpoints.set_index("epoch").round(3))

# Save tables to CSV for reporting
metrics_df.to_csv("results/plots/evaluation_summary.csv")
checkpoints.to_csv("results/plots/training_checkpoints.csv")
