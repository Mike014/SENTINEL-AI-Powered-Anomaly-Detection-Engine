from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import Model

TIMESTEPS = 30
N_FEATURES = 2
LATENT_DIM = 16

def build_autoencoder(timesteps, n_features, latent_dim):
    inputs = keras.Input(shape=(timesteps, n_features))

    encoder = layers.LSTM(latent_dim, return_sequences=False, name="LSTM_Encoder")(inputs)

    bridge = layers.RepeatVector(timesteps, name="Repeat_Vector")(encoder)

    decoder = layers.LSTM(latent_dim, return_sequences=True, name="LSTM_Decoder")(bridge)

    outputs = layers.TimeDistributed(layers.Dense(n_features), name="Output_Reconstruction")(decoder)

    autoencoder = Model(inputs=inputs, outputs=outputs, name="LSTM_Autoencoder")

    return autoencoder

if __name__ == "__main__":
    autoencoder = build_autoencoder(TIMESTEPS, N_FEATURES, LATENT_DIM)
    autoencoder.summary()