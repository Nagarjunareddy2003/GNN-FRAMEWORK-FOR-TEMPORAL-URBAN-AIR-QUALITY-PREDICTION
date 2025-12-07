import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
from model import TemporalGNN
from loader import load_test_data, reverse_zscore

@st.cache_data
def generate_and_save_predictions():
    model = TemporalGNN(node_features=18, periods=12)
    model.load_state_dict(torch.load("temporalgnn_model.pt", map_location="cpu"))
    model.eval()
    dataset_test, mean, std = load_test_data()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for snapshot in dataset_test:
            y_hat = model(snapshot.x, snapshot.edge_index, snapshot.edge_attr)
            y_hat = reverse_zscore(y_hat.numpy(), mean, std)
            y_true = reverse_zscore(snapshot.y.numpy(), mean, std)
            all_preds.append(y_hat)
            all_targets.append(y_true)

    np.save("preds.npy", np.stack(all_preds))
    np.save("targets.npy", np.stack(all_targets))
    return "✅ Predictions saved!"

st.set_page_config(page_title="NO₂ Forecast Dashboard", layout="wide")
st.title("📈 Air Quality Forecasting with A3T-GCN")

# Sidebar to generate predictions if needed
if st.sidebar.button("🔄 Generate Predictions"):
    message = generate_and_save_predictions()
    st.sidebar.success(message)
    st.experimental_rerun()

# Load saved predictions
preds = np.load("preds.npy")      # shape: [snapshots, 24, 12]
targets = np.load("targets.npy")  # shape: [snapshots, 24, 12]

view = st.sidebar.radio("Choose View", ["Single Station", "Overview"])

# ---------- Single Station View ----------
if view == "Single Station":
    station_id = st.sidebar.slider("Select Station ID", 0, 23, 10)
    pred = preds[:, station_id, :].flatten()
    actual = targets[:, station_id, :].flatten()

    # Slice to show only time steps 40000 to 50000
    x_start, x_end = 0, 800
    if len(pred) < x_end:
        x_end = len(pred)
        x_start = max(0, x_end - 1000)

    pred_slice = pred[x_start:x_end]
    actual_slice = actual[x_start:x_end]
    x_range = np.arange(x_start, x_end)

    st.subheader(f"📍 Station {station_id} Forecast (Time Steps {x_start}–{x_end})")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_range, actual_slice, label='Actual', linestyle='--')
    ax.plot(x_range, pred_slice, label='Predicted')
    ax.set_xlabel("Time")
    ax.set_ylabel("NO₂ Concentration (ug/m³)")
    ax.set_title(f"NO₂ Forecast for Station {station_id}")
    ax.legend()
    st.pyplot(fig)

    st.metric("RMSE", f"{np.sqrt(mean_squared_error(actual_slice, pred_slice)):.2f}")
    st.metric("MAE", f"{mean_absolute_error(actual_slice, pred_slice):.2f}")
    st.metric("R² Score", f"{r2_score(actual_slice, pred_slice):.2f}")

# ---------- Overview View ----------
else:
    avg_pred = preds.mean(axis=1).flatten()
    avg_actual = targets.mean(axis=1).flatten()
    pred_map = preds[:, :, -1]  # shape: [samples, 24]
    actual_map = targets[:, :, -1]

    st.subheader("🌍 Average NO₂ Forecast Across All Stations")
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(avg_actual, label='Actual Avg', linestyle='--')
    ax1.plot(avg_pred, label='Predicted Avg')
    ax1.set_xlabel("Time")
    ax1.set_ylabel("NO₂ Concentration (ug/m³)")
    ax1.set_title("Average Forecast vs Actual")
    ax1.legend()
    st.pyplot(fig1)

    st.subheader("📊 Heatmaps")
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    sns.heatmap(actual_map.T, cmap="YlGnBu", ax=ax2)
    ax2.set_title("Actual NO₂ Heatmap (Last Hour)")
    ax2.set_xlabel("Time Window")
    ax2.set_ylabel("Station")
    st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(12, 6))
    sns.heatmap(pred_map.T, cmap="Oranges", ax=ax3)
    ax3.set_title("Predicted NO₂ Heatmap (Last Hour)")
    ax3.set_xlabel("Time Window")
    ax3.set_ylabel("Station")
    st.pyplot(fig3)

    st.subheader("📈 Metrics")
    st.metric("RMSE", f"{np.sqrt(mean_squared_error(avg_actual, avg_pred)):.2f}")
    st.metric("MAE", f"{mean_absolute_error(avg_actual, avg_pred):.2f}")
    st.metric("R² Score", f"{r2_score(avg_actual, avg_pred):.2f}")