# Name : Aazar Khan | Roll No 26i-3197
# Name : Muhammad Hadi Arsal | Roll No 26i-3191
# Name : Abdul Rafay | Roll NO 26i-3201
#Calculus Project SE _ D : 

import os
import traceback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.neural_network import MLPRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "MT1003_F26_Project_Dataset.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "project_o.utputs")
def rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))
def make_mlp(rate):
    return MLPRegressor(hidden_layer_sizes=(2,), activation="tanh", solver="sgd",
                        learning_rate_init=rate, max_iter=2000, random_state=42,
                        tol=1e-8, n_iter_no_change=200, momentum=0.9, batch_size=16)
def save_plot(name):
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, name), dpi=200)
    plt.close()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_FILE)
    X = df[["brightness_pct", "cpu_usage_pct"]].to_numpy(dtype=float) / 100
    y = df["battery_drain_pct_per_hour"].to_numpy(dtype=float)
    train = df["split"].eq("train").to_numpy()
    test = df["split"].eq("test").to_numpy()
    X_train, X_test, y_train, y_test = X[train], X[test], y[train], y[test]

    models = {}
    for rate in (0.001, 0.01, 0.05):
        model = make_mlp(rate).fit(X_train, y_train)
        models[rate] = model
        print(f"LR={rate}: iterations={model.n_iter_}, loss={model.loss_:.6f}, "
              f"train RMSE={rmse(y_train, model.predict(X_train)):.6f}, "
              f"test RMSE={rmse(y_test, model.predict(X_test)):.6f}")

    network = models[0.01]
    test_pred = network.predict(X_test)
    baseline = LinearRegression().fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    print("\nSelected neural network:")
    print("Iterations:", network.n_iter_)
    print("Training loss:", network.loss_)
    print("Training RMSE:", rmse(y_train, network.predict(X_train)))
    print("Test RMSE:", rmse(y_test, test_pred))
    print("\nLinear baseline:")
    print("Coefficients (brightness, CPU):", baseline.coef_)
    print("Intercept:", baseline.intercept_)
    print("Test RMSE:", rmse(y_test, baseline_pred))

    results = df.loc[test, ["sample_id", "brightness_pct", "cpu_usage_pct",
                            "battery_drain_pct_per_hour"]].copy()
    results["neural_network_prediction"] = test_pred
    results["linear_prediction"] = baseline_pred
    results.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)
    print("\nTest prediction table:")
    print(results.head(10).round(4).to_string(index=False))

    scenarios = pd.DataFrame({
        "brightness_pct": [30, 90],
        "cpu_usage_pct": [20, 80],
        "predicted_drain_pct_per_hour": network.predict(np.array([[0.30, 0.20], [0.90, 0.80]]))
    })
    scenarios.to_csv(os.path.join(OUTPUT_DIR, "scenario_predictions.csv"), index=False)
    print("\nScenario predictions:")
    print(scenarios.to_string(index=False))

    plt.figure(figsize=(8, 4.5))
    plt.plot(network.loss_curve_)
    plt.xlabel("Iteration")
    plt.ylabel("Training loss")
    plt.title("Training loss (learning rate 0.01)")
    save_plot("training_loss_selected.png")

    plt.figure(figsize=(8, 4.5))
    for rate, model in models.items():
        plt.plot(model.loss_curve_, label=f"learning rate={rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Training loss")
    plt.title("Learning-rate comparison")
    plt.legend()
    save_plot("learning_rate_comparison.png")

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, test_pred)
    low = min(y_test.min(), test_pred.min())
    high = max(y_test.max(), test_pred.max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual battery drain (% points/hour)")
    plt.ylabel("Predicted battery drain (% points/hour)")
    plt.title("Test set: actual vs predicted")
    save_plot("actual_vs_predicted.png")

    plt.figure(figsize=(9, 4.5))
    plt.plot(y_test, marker="o", label="Actual")
    plt.plot(test_pred, marker="x", label="Neural network")
    plt.xlabel("Test observation")
    plt.ylabel("Battery drain (% points/hour)")
    plt.title("Test observations: actual and predicted")
    plt.legend()
    save_plot("test_predictions.png")

    print(f"\nOutputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    input("\nPress Enter to close...")