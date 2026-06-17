import numpy as np
import time
import os
import tensorflow as tf
from preprocessing import (
    load_and_segment,
    normalize_features,
    build_sequences,
    split_train_val,
    WINDOW_SIZE,
)

MODEL_PATH = "sentinel_autoencoder.keras"


def representative_dataset(val_seqs, n_samples=100):
    """Generator per la calibrazione INT8 (representative dataset).

    Usa sequenze REALI dal validation set, non dati sintetici:
    la calibrazione deve riflettere la distribuzione effettiva
    degli input che il modello vedrà in produzione. Se usassimo
    dati sintetici, i range di quantizzazione sarebbero sballati.
    """
    n = min(n_samples, len(val_seqs))
    indices = np.random.choice(len(val_seqs), n, replace=False)
    for idx in indices:
        yield [val_seqs[idx : idx + 1].astype(np.float32)]


def convert_tflite(model, val_seqs, output_path, mode="fp16"):
    """Converte il modello Keras in TFLite con quantizzazione.

    mode="fp16":  pesi in float16, attivazioni in float32
                  (nessuna perdita di accuratezza, ~2x compressione)
    mode="int8":  full-integer quantization — pesi e attivazioni in INT8
                  (massima compressione, richiede calibrazione)

    Nota: usa tf.saved_model.save + TFLiteConverter.from_saved_model
    invece di from_keras_model() per evitare incompatibilità con Keras 3.
    """
    saved_model_dir = "saved_model_tmp"
    model.export(saved_model_dir)
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Necessario per modelli con LSTM esportati da Keras 3:
    # evita TensorListReserve non legalizzabili durante la conversione.
    converter.experimental_enable_resource_variables = True
    converter._experimental_lower_tensor_list_ops = False

    if mode == "fp16":
        converter.target_spec.supported_types = [tf.float16]
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]

    elif mode == "int8":
        converter.representative_dataset = lambda: representative_dataset(val_seqs)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.float32

    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    if os.path.isdir(saved_model_dir):
        import shutil
        shutil.rmtree(saved_model_dir)

    return tflite_model


def measure_latency(interpreter, input_data, n_runs=100):
    """Latenza media di inferenza su CPU (n_runs ripetizioni).

    100 run danno una misura stabile: un singolo timing è rumoroso
    a causa di frequenza CPU, cache, e scheduling del sistema operativo.
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    times = []
    for _ in range(n_runs):
        start = time.perf_counter_ns()
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details[0]["index"])
        end = time.perf_counter_ns()
        times.append((end - start) / 1_000_000)

    return np.mean(times), np.std(times), np.min(times), np.max(times)


def main():
    print("=" * 55)
    print("  TFLite Converter — Sentinel Autoencoder")
    print("=" * 55)

    print("\n[1/4] Caricamento modello Keras...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"      Modello caricato: {MODEL_PATH}")

    print("\n[2/4] Preparazione validation set per calibrazione...")
    df = load_and_segment("sentinel_training.csv")
    df, scaler = normalize_features(df, ["cpu_usage_pct", "ram_usage_pct"])
    sequences = build_sequences(df, ["cpu_usage_pct", "ram_usage_pct"], WINDOW_SIZE)
    _, val_seqs = split_train_val(sequences)
    print(f"      Validation set shape: {val_seqs.shape}")

    print("\n[3/4] Conversione in TFLite FP16...")
    tflite_fp16 = convert_tflite(
        model, val_seqs, "sentinel_fp16.tflite", mode="fp16"
    )
    fp16_size_kb = os.path.getsize("sentinel_fp16.tflite") / 1024
    print(f"      Salvato: sentinel_fp16.tflite ({fp16_size_kb:.1f} KB)")

    print("\n[4/4] Conversione in TFLite INT8 full-integer...")
    try:
        tflite_int8 = convert_tflite(
            model, val_seqs, "sentinel_int8.tflite", mode="int8"
        )
        int8_size_kb = os.path.getsize("sentinel_int8.tflite") / 1024
        print(f"      Salvato: sentinel_int8.tflite ({int8_size_kb:.1f} KB)")
        int8_ok = True
    except Exception as e:
        print(f"      ERRORE: conversione INT8 fallita: {e}")
        print("      (alcuni operatori LSTM potrebbero non supportare INT8)")
        int8_ok = False
        int8_size_kb = 0

    print("\n" + "=" * 55)
    print("  BENCHMARK LATENZA (100 run per variante, CPU)")
    print("=" * 55)

    sample = val_seqs[0:1].astype(np.float32)

    variants = [("FP16", "sentinel_fp16.tflite", None, None)]
    if int8_ok:
        variants.append(("INT8", "sentinel_int8.tflite", None, None))

    for name, path, _, _ in variants:
        interpreter = tf.lite.Interpreter(model_path=path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()

        if name == "INT8":
            scale, zp = input_details[0]["quantization"]
            input_data = (sample / scale + zp).astype(np.int8)
        else:
            input_data = sample

        mean_ms, std_ms, min_ms, max_ms = measure_latency(
            interpreter, input_data, n_runs=100
        )

        size_kb = os.path.getsize(path) / 1024
        print(f"\n  {name}:")
        print(f"    Dimensione file:  {size_kb:.1f} KB")
        print(f"    Latenza media:    {mean_ms:.3f} ms")
        print(f"    Deviazione std:   {std_ms:.3f} ms")
        print(f"    Min:              {min_ms:.3f} ms")
        print(f"    Max:              {max_ms:.3f} ms")

    print("\n" + "=" * 55)
    print("  CONFRONTO")
    print("=" * 55)
    print(f"  FP16: {fp16_size_kb:.1f} KB")
    if int8_ok:
        print(f"  INT8: {int8_size_kb:.1f} KB")
        ratio = int8_size_kb / fp16_size_kb
        print(f"  Rapporto INT8/FP16: {ratio:.2f}x")
    print()
    print("  La scelta tra FP16 e INT8 va fatta manualmente")
    print("  valutando il trade-off tra dimensione, latenza,")
    print("  accuratezza e compatibilità hardware.")
    print("=" * 55)


if __name__ == "__main__":
    main()
