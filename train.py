from preprocessing import load_and_segment, normalize_features, build_sequences, split_train_val, WINDOW_SIZE
from model import build_autoencoder, TIMESTEPS, N_FEATURES, LATENT_DIM
from tensorflow.keras.callbacks import EarlyStopping
import joblib

EPOCHS = 100
BATCH_SIZE = 32

def main():
    print("Caricamento dati e calcolo dei segmenti...")
    df_raw = load_and_segment("sentinel_training.csv")

    print("Normalizzazione delle feature...")
    feature_cols = ['cpu_usage_pct', 'ram_usage_pct']
    df_norm, scaler = normalize_features(df_raw, feature_cols)

    joblib.dump(scaler, "sentinel_scaler.pkl")
    print("Scaler salvato su disco come 'sentinel_scaler.pkl'")

    print("Generazione delle sliding window tridimensionali...")
    sequences = build_sequences(df_norm, feature_cols, window_size=WINDOW_SIZE)

    print("Suddivisione in Train e Validation set...")
    train_sequences, val_sequences = split_train_val(sequences, val_ratio=0.2)
    print(f"Shape del Train: {train_sequences.shape}")
    print(f"Shape del Validation: {val_sequences.shape}")

    print("Inizializzazione dell'architettura dell'Autoencoder LSTM...")
    autoencoder = build_autoencoder(timesteps=TIMESTEPS, n_features=N_FEATURES, latent_dim=LATENT_DIM)
    autoencoder.summary()

    autoencoder.compile(optimizer="adam", loss="mse")
    print("Modello compilato correttamente.")

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        mode="min",
        restore_best_weights=True,
        verbose=1
    )

    print("Avvio della fase di training...")
    history = autoencoder.fit(
        x=train_sequences,
        y=train_sequences,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(val_sequences, val_sequences),
        callbacks=[early_stopping],
        shuffle=True,
        verbose=1
    )

    model_filename = "sentinel_autoencoder.keras"
    autoencoder.save(model_filename)
    print(f"Training completato con successo! Modello salvato in: '{model_filename}'")

if __name__ == "__main__":
    main()