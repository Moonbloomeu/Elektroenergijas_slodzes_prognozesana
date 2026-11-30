"""
STEP 3 - Load the saved neural network and predict the power load
         from weather data typed in by the user.

Needs neural_network.pt, which is created by 2_train_models.py
"""

from datetime import datetime

import torch
from torch import nn

MODEL_FILE = "neural_network.pt"

# Device agnostic code: use the GPU (cuda) if there is one, otherwise the CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ----------------------------------------------------------------- load the model
# The file holds the weights plus the numbers used to normalise the data in step 2
checkpoint = torch.load(MODEL_FILE, map_location=device)
feature_names = checkpoint["feature_names"]

# The structure MUST be identical to the neural network in 2_train_models.py
model = nn.Sequential(
    nn.Linear(len(feature_names), 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
).to(device)
model.load_state_dict(checkpoint["state_dict"])
model.eval()  # switch to prediction mode

x_mean = torch.tensor(checkpoint["x_mean"], dtype=torch.float32, device=device)
x_std = torch.tensor(checkpoint["x_std"], dtype=torch.float32, device=device)
y_mean, y_std = checkpoint["y_mean"], checkpoint["y_std"]


def ask(prompt, convert):
    """Keep asking until the typed text can be converted (e.g. to a number)."""
    while True:
        try:
            return convert(input(prompt))
        except ValueError:
            print("  Invalid input, please try again.")


def to_datetime(text):
    """Turn text like '2026-01-15 18:00' into a date and time."""
    return datetime.strptime(text.strip(), "%Y-%m-%d %H:%M")


# Questions for the weather inputs, with the units that 1_prepare_data.py produces.
# Only the inputs that the model was trained with are asked (solar radiation can be missing).
WEATHER_PROMPTS = {
    "temperature": "Temperature (degrees C): ",
    "wind_speed": "Wind speed (m/s, the combined speed, not a single component): ",
    "solar_radiation": "Solar radiation (W/m2): ",
}


# ----------------------------------------------------------------- predict
print("\nEnter the weather for Latvia (an average over the whole country).")

while True:
    when = ask("Date and hour in Latvian local time (YYYY-MM-DD HH:MM): ", to_datetime)

    # Collect every input by name, so the order always matches the trained model
    values = {name: ask(prompt, float)
              for name, prompt in WEATHER_PROMPTS.items() if name in feature_names}
    values["hour"] = when.hour
    values["day_of_week"] = when.weekday()  # Monday = 0 ... Sunday = 6
    values["month"] = when.month            # January = 1 ... December = 12

    features = torch.tensor([[values[name] for name in feature_names]],
                            dtype=torch.float32, device=device)

    features = (features - x_mean) / x_std  # normalise the same way as in training
    with torch.inference_mode():
        normalised_prediction = model(features)

    predicted_load = normalised_prediction.item() * y_std + y_mean  # back to MW
    print(f"\nPredicted power load: {predicted_load:.1f} MW\n")

    if input("Predict another one? (y/n): ").strip().lower() != "y":
        break
