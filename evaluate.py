import numpy as np
from tensorflow import keras
from preprocessing import load_and_segment, normalize_features, build_sequences, split_train_val, WINDOW_SIZE

def reconstruction_error(model, sequences):
    predictions = model.predict(sequences, verbose=0)
    squared_errors = np.square(sequences - predictions)
    mse_per_sequence = np.mean(squared_errors, axis=(1, 2))
    return mse_per_sequence


def generate_synthetic_anomalies(n_samples, timesteps, n_features):
    anomalies = np.zeros((n_samples, timesteps, n_features))
    
    third = n_samples // 3

    cpu_spikes = np.ones((third, timesteps, n_features)) * 0.9
    noise_spike = np.random.uniform(-0.05, 0.08, size=cpu_spikes.shape)
    anomalies[:third] = np.clip(cpu_spikes + noise_spike, 0.0, 1.0)

    leak_trend = np.linspace(0.1, 0.95, num=timesteps)
    leak_pattern = np.tile(leak_trend, (third, n_features, 1))
    leak_pattern = np.transpose(leak_pattern, (0, 2, 1))
    noise_leak = np.random.normal(0, 0.02, size=leak_pattern.shape)
    anomalies[third:2*third] = np.clip(leak_pattern + noise_leak, 0.0, 1.0)

    remaining = n_samples - 2 * third
    saturated = np.ones((remaining, timesteps, n_features)) * 1.0
    anomalies[2*third:] = saturated

    return anomalies

if __name__ == "__main__":
    autoencoder = keras.models.load_model("sentinel_autoencoder.keras")

    df = load_and_segment("sentinel_training.csv")
    df, scaler = normalize_features(df, ["cpu_usage_pct", "ram_usage_pct"])
    sequences = build_sequences(df, ["cpu_usage_pct", "ram_usage_pct"], WINDOW_SIZE)
    _, val_seqs = split_train_val(sequences)

    normal_errors = reconstruction_error(autoencoder, val_seqs)

    anomalies = generate_synthetic_anomalies(n_samples=50, timesteps=WINDOW_SIZE, n_features=2)
    anomaly_errors = reconstruction_error(autoencoder, anomalies)

    print("--- DATI NORMALI ---")
    print(f"Errore medio: {normal_errors.mean():.5f}  |  std: {normal_errors.std():.5f}")
    print(f"Min: {normal_errors.min():.5f}  |  Max: {normal_errors.max():.5f}")

    print("\n--- ANOMALIE SINTETICHE ---")
    print(f"Errore medio: {anomaly_errors.mean():.5f}  |  std: {anomaly_errors.std():.5f}")
    print(f"Min: {anomaly_errors.min():.5f}  |  Max: {anomaly_errors.max():.5f}")

    gap = anomaly_errors.mean() / normal_errors.mean()
    print(f"\nRapporto anomalie/normali: {gap:.1f}x")