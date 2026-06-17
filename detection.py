import numpy as np
import json
from tensorflow import keras
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from preprocessing import load_and_segment, normalize_features, build_sequences, split_train_val, WINDOW_SIZE
from evaluate import reconstruction_error, generate_synthetic_anomalies

PERCENTILE = 99

def compute_threshold(normal_errors, percentile=PERCENTILE):
    threshold = np.percentile(normal_errors, percentile)
    return threshold

def classify(errors, threshold):
    return errors > threshold

def log_alert(event, log_path="sentinel_alerts.log"):
    with open(log_path, "a") as f:
        f.write(json.dumps(event) + "\n")

def test_10min_window(val_seqs, autoencoder, threshold, window_minutes=10, samples_per_second=1):
    n_sequences_needed = (window_minutes * 60 * samples_per_second) - WINDOW_SIZE + 1
    test_window = val_seqs[:n_sequences_needed]  # primo blocco consecutivo

    errors = reconstruction_error(autoencoder, test_window)
    flags = classify(errors, threshold)

    n_false_positives = flags.sum()
    print(f"\n--- TEST FINESTRA 10 MINUTI ---")
    print(f"Sequenze testate: {len(test_window)}")
    print(f"Falsi positivi: {n_false_positives}")
    print(f"DoD 'zero false positive su 10 minuti': {'RAGGIUNTA' if n_false_positives == 0 else 'NON RAGGIUNTA'}")

    return n_false_positives

def severity_score(errors, threshold):
    ratios = errors / threshold
    conditions = [
        ratios <= 1.,
        (ratios > 1.0) & (ratios <= 1.5),
        (ratios > 1.5) & (ratios <= 2.5),
        ratios > 2.5
    ]
    categories = ["normal", "low", "medium", "critical"]
    severity_array = np.select(conditions, categories, default="unknown")
    return severity_array.tolist()

if __name__ == "__main__":
    autoencoder = keras.models.load_model("sentinel_autoencoder.keras")

    df = load_and_segment("sentinel_training.csv")
    df, scaler = normalize_features(df, ["cpu_usage_pct", "ram_usage_pct"])
    sequences = build_sequences(df, ["cpu_usage_pct", "ram_usage_pct"], WINDOW_SIZE)
    _, val_seqs = split_train_val(sequences)

    normal_errors = reconstruction_error(autoencoder, val_seqs)

    threshold = compute_threshold(normal_errors)
    print(f"Soglia calcolata (percentile {PERCENTILE}): {threshold:.5f}")

    predictions = classify(normal_errors, threshold)
    n_flagged = predictions.sum()
    print(f"Sequenze normali erroneamente segnalate come anomalia: {n_flagged}/{len(normal_errors)}")

    anomalies = generate_synthetic_anomalies(n_samples=50, timesteps=WINDOW_SIZE, n_features=2)
    anomaly_errors = reconstruction_error(autoencoder, anomalies)

    severities = severity_score(anomaly_errors, threshold)

    print("\n--- DISTRIBUZIONE SEVERITY (anomalie sintetiche) ---")
    unique, counts = np.unique(severities, return_counts=True)
    for category, count in zip(unique, counts):
        print(f"{category}: {count}/{len(severities)}")

    # --- Valutazione formale: Precision, Recall, F1, AUC-ROC ---
    all_sequences = np.concatenate([val_seqs, anomalies], axis=0)
    y_true = np.concatenate([
        np.zeros(len(val_seqs)),
        np.ones(len(anomalies))
    ])

    all_errors = reconstruction_error(autoencoder, all_sequences)
    y_pred = classify(all_errors, threshold).astype(int)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, all_errors)

    print("\n--- METRICHE DI CLASSIFICAZIONE ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC-ROC:   {auc:.4f}")

    target_f1 = 0.80
    status = "RAGGIUNTA" if f1 > target_f1 else "NON RAGGIUNTA"
    print(f"\nDefinition of Done (F1 > {target_f1}): {status}")
    
    print("\n--- GENERAZIONE ALERT LOG ---")
    n_logged = 0
    for i, (error, severity) in enumerate(zip(anomaly_errors, severities)):
        is_anomaly = classify(np.array([error]), threshold)[0]
        if is_anomaly:
            event = {
                "sequence_index": int(i),
                "reconstruction_error": float(error),
                "threshold": float(threshold),
                "severity": severity,
                "ratio": float(error / threshold)
            }
            log_alert(event)
            n_logged += 1

    print(f"Alert scritti in sentinel_alerts.log: {n_logged}/{len(anomaly_errors)}")

    test_10min_window(val_seqs, autoencoder, threshold)