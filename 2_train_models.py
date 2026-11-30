"""
STEP 2 - Train a linear regression model and a simple neural network (PyTorch)
         on merged_data.csv, save both models and save a comparison plot.

merged_data.csv can hold several years of data. It is split by TIME (never randomly):
    training   - the oldest data, the models learn from it
    test       - the last 12 months, used only for the final comparison

Saved files:
    linear_regression.pt   - the linear regression model
    neural_network.pt      - the neural network model (used by 3_predict_load.py)
    load_comparison.png    - actual vs day-ahead vs linear regression vs neural network
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import random


#------------------------------------------------------------------- seed
def set_seed(seed_value):
    """Code for reproducibility"""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        # Force PyTorch to use deterministic algorithms where possible
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

# ----------------------------------------------------------------- settings
DATA_FILE = "merged_data.csv"
TEST_MONTHS = 12         # the LAST 12 months are the test period (a full year, so every season is in it)

EPOCHS = 1000
LEARNING_RATE = 0.01
PLOT_HOURS = 7 * 24      # how many hours of the test period are drawn in the plot

# Device agnostic code: use the GPU (cuda) if there is one, otherwise the CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ----------------------------------------------------------------- load data
df = pd.read_csv(DATA_FILE, parse_dates=["time"])

# Power load depends a lot on the time of day, the day of the week and the season, so add those
# as inputs too. People follow Latvian local time while the data is in UTC, so convert first.
local_time = df["time"].dt.tz_localize("UTC").dt.tz_convert("Europe/Riga")
df["hour"] = local_time.dt.hour
df["day_of_week"] = local_time.dt.day_of_week  # Monday = 0 ... Sunday = 6
df["month"] = local_time.dt.month            # January = 1 ... December = 12

# Use the weather columns that exist in the file (solar radiation can be missing)
weather_columns = [c for c in ["temperature", "wind_speed", "solar_radiation"] if c in df.columns]
FEATURES = weather_columns + ["hour", "day_of_week", "month"]
TARGET = "actual_load"
print(f"Model inputs: {FEATURES}")

# Warn about long gaps in the data (for example a missing half year of weather data)
jumps = df["time"].diff()
for i in jumps.index[jumps > pd.Timedelta(days=7)]:
    print(f"WARNING: there is no data between {df['time'][i - 1]} and {df['time'][i]}. "
          f"Check the 'Hours per month' table printed by 1_prepare_data.py.")

# Split by time
end = df["time"].max().ceil("D")
test_start = end - pd.DateOffset(months=TEST_MONTHS)
end = df["time"].max().ceil("D")
test_start = end - pd.DateOffset(months=TEST_MONTHS)

train_df = df[df["time"] < test_start]
test_df = df[df["time"] >= test_start]

parts = [("Training", train_df), ("Test", test_df)]

empty_parts = [part_name for part_name, part in parts if len(part) == 0]
if empty_parts:
    raise SystemExit(
        f"No data in the {' and '.join(empty_parts)} period. {DATA_FILE} covers "
        f"{df['time'].min()} -> {df['time'].max()}, but the split needs data in these periods:\n"
        "fix missing months in 1_prepare_data.py")

for part_name, part in parts:
    print(f"{part_name:<10}: {part['time'].min()} -> {part['time'].max()}  ({len(part)} hours)")

# Normalise: subtract the mean and divide by the standard deviation (training data only).
# Neural networks train much better when all numbers are of a similar size.
x_mean, x_std = train_df[FEATURES].mean(), train_df[FEATURES].std()
y_mean, y_std = float(train_df[TARGET].mean()), float(train_df[TARGET].std())


def make_inputs(data):
    """Convert the feature columns to a normalised tensor on the chosen device."""
    values = ((data[FEATURES] - x_mean) / x_std).values
    return torch.tensor(values, dtype=torch.float32, device=device)


def make_targets(data):
    """Convert the actual load column to a normalised tensor (one column) on the device."""
    values = ((data[[TARGET]] - y_mean) / y_std).values
    return torch.tensor(values, dtype=torch.float32, device=device)


X_train, y_train = make_inputs(train_df), make_targets(train_df)
X_test = make_inputs(test_df)

# ----------------------------------------------------------------- the models
# Linear regression = a single linear layer: load = w1*x1 + w2*x2 + ... + bias
linear_model = nn.Linear(len(FEATURES), 1).to(device)

# Simple neural network: 2 hidden layers with ReLU activations
neural_net = nn.Sequential(
    nn.Linear(len(FEATURES), 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
).to(device)


# ----------------------------------------------------------------- training
def train(model, name):
    """Train a model with the Adam optimiser"""
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss = loss_fn(model(X_train), y_train)  # 1. predict + measure the error
        optimizer.zero_grad()                    # 2. clear old gradients
        loss.backward()                          # 3. compute new gradients
        optimizer.step()                         # 4. update the weights

        if epoch % 100 == 0:
            print(f"[{name}] epoch {epoch}/{EPOCHS} | train loss {loss.item():.4f}")


train(linear_model, "Linear regression")
train(neural_net, "Neural network")


# ----------------------------------------------------------------- saving
def save_model(model, path):
    """Save the weights and the normalisation numbers, so that the prediction
    script can turn weather values into the model's inputs and back to MW."""
    torch.save({
        "state_dict": model.state_dict(),
        "feature_names": FEATURES,
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean,
        "y_std": y_std,
    }, path)
    print(f"Saved {path}")


save_model(linear_model, "linear_regression.pt")
save_model(neural_net, "neural_network.pt")


# ----------------------------------------------------------------- predictions
def predict(model, inputs):
    """Predict the load in MW (the normalisation is reversed) as a numpy array."""
    model.eval()
    with torch.inference_mode():
        normalised = model(inputs)
    return (normalised * y_std + y_mean).cpu().numpy().flatten()


actual = test_df[TARGET].values
day_ahead = test_df["day_ahead_load"].values
linear_pred = predict(linear_model, X_test)
neural_pred = predict(neural_net, X_test)

# Mean absolute error (in MW) on the test period 
print(f"\nMean absolute error on the test period ({test_df['time'].min()} -> {test_df['time'].max()}):")
for name, prediction in [("Day-ahead prediction", day_ahead),
                         ("Linear regression", linear_pred),
                         ("Neural network", neural_pred)]:
    print(f"  {name:<22}: {np.mean(np.abs(actual - prediction)):.1f} MW")

# ----------------------------------------------------------------- plot
n = PLOT_HOURS
times = test_df["time"].values[:n]

plt.figure(figsize=(14, 6))
plt.plot(times, actual[:n], label="Faktiskā slodze", color="black", linewidth=2)
plt.plot(times, day_ahead[:n], label="Dienu iepriekš prognoze", color="tab:blue", linestyle="--")
plt.plot(times, linear_pred[:n], label="Lineārā regresija", color="tab:orange")
plt.plot(times, neural_pred[:n], label="Neirona Tīkls (Adam)", color="tab:green")
plt.xlabel("Laiks")
plt.ylabel("Elektrības slodze (MW)")
plt.title(f"Elektro tīkla slodzes salīdzinājums (pirmajās {n // 24} dienās no testa perioda)")
plt.legend()
plt.grid(alpha=0.3)
plt.gcf().autofmt_xdate()
plt.tight_layout()
plt.savefig("load_comparison.png", dpi=150)
print("Saved load_comparison.png")
