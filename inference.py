"""
=============================================================================
BONUS: Architecture Experiments - LSTM Text Generation
=============================================================================
Trains multiple model variants and compares their validation loss.
Run this AFTER lstm_text_generator.py has created the tokenizer.

Experiments
-----------
1. Baseline    : 2-layer LSTM (128 → 64),  seq_len=30
2. Deeper      : 3-layer LSTM (256 → 128 → 64), seq_len=30
3. Longer seq  : 2-layer LSTM (128 → 64),  seq_len=50
4. Wider LSTM  : 2-layer LSTM (256 → 128), seq_len=30
5. Compact     : 1-layer LSTM (64),         seq_len=20

Results are printed as a comparison table and saved to outputs/experiment_results.txt
=============================================================================
"""

import os
import re
import time
import pickle
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# =============================================================================
# Experiment Definition
# =============================================================================

@dataclass
class Experiment:
    name        : str
    seq_length  : int
    lstm_layers : list[int]     # unit sizes per LSTM layer
    dropout     : float  = 0.3
    embedding   : int    = 64
    epochs      : int    = 20
    batch_size  : int    = 128
    patience    : int    = 3


EXPERIMENTS = [
    Experiment("Baseline (2L-128/64, seq=30)",   seq_length=30, lstm_layers=[128, 64]),
    Experiment("Deeper (3L-256/128/64, seq=30)", seq_length=30, lstm_layers=[256, 128, 64]),
    Experiment("Longer seq (2L-128/64, seq=50)", seq_length=50, lstm_layers=[128, 64]),
    Experiment("Wider (2L-256/128, seq=30)",     seq_length=30, lstm_layers=[256, 128]),
    Experiment("Compact (1L-64, seq=20)",        seq_length=20, lstm_layers=[64]),
]


# =============================================================================
# Helpers
# =============================================================================

DATASET_URL  = "https://www.gutenberg.org/cache/epub/100/pg100.txt"
DATASET_PATH = "data/shakespeare.txt"
TEXT_LIMIT   = 300_000   # characters used (keep experiments fast)
MAX_WORDS    = 8_000
TRAIN_SPLIT  = 0.90


def load_clean_text() -> str:
    """Download (if needed) and clean the Shakespeare dataset."""
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATASET_PATH):
        print(f"[INFO] Downloading dataset …")
        urllib.request.urlretrieve(DATASET_URL, DATASET_PATH)
    with open(DATASET_PATH, encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    # Strip Gutenberg header/footer
    for marker in ["*** START OF THE PROJECT GUTENBERG", "THE SONNETS"]:
        if marker in raw:
            raw = raw[raw.index(marker):]
            raw = raw[raw.index("\n") + 1:]
            break
    text = raw.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:TEXT_LIMIT]


def build_sequences(text: str, tokenizer: Tokenizer, seq_length: int, vocab_size: int):
    """Build X, y for a given sequence length using a pre-fitted tokenizer."""
    tokens = tokenizer.texts_to_sequences([text])[0]
    X_raw, y_raw = [], []
    for i in range(len(tokens) - seq_length):
        X_raw.append(tokens[i : i + seq_length])
        y_raw.append(tokens[i + seq_length])
    X = np.array(X_raw, dtype=np.int32)
    y = to_categorical(y_raw, num_classes=vocab_size)
    cutoff = int(len(X) * TRAIN_SPLIT)
    return X[:cutoff], y[:cutoff], X[cutoff:], y[cutoff:]


def build_model(exp: Experiment, vocab_size: int) -> tf.keras.Model:
    """Dynamically build an LSTM model from an Experiment config."""
    layers = [
        Embedding(vocab_size, exp.embedding, input_length=exp.seq_length, name="emb")
    ]
    for idx, units in enumerate(exp.lstm_layers):
        return_seq = idx < len(exp.lstm_layers) - 1  # True for all but last
        layers.append(LSTM(units, return_sequences=return_seq, name=f"lstm_{idx+1}"))
        layers.append(Dropout(exp.dropout, name=f"drop_{idx+1}"))
    layers.append(Dense(vocab_size, activation="softmax", name="output"))

    model = Sequential(layers, name=exp.name.replace(" ", "_"))
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def run_experiment(exp: Experiment, text: str, tokenizer: Tokenizer, vocab_size: int) -> dict:
    """Train one experiment and return result metrics."""
    print(f"\n{'='*65}")
    print(f"  EXPERIMENT: {exp.name}")
    print(f"{'='*65}")
    print(f"  Seq len={exp.seq_length} | LSTMs={exp.lstm_layers} | dropout={exp.dropout}")

    X_tr, y_tr, X_val, y_val = build_sequences(text, tokenizer, exp.seq_length, vocab_size)
    print(f"  Train: {len(X_tr):,} | Val: {len(X_val):,}")

    model = build_model(exp, vocab_size)
    model.summary(print_fn=lambda x: None)  # suppress for cleaner output
    total_params = model.count_params()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=exp.patience, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=0),
    ]

    t0 = time.time()
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=exp.epochs,
        batch_size=exp.batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.time() - t0
    epochs_run = len(history.history["val_loss"])
    best_val_loss = min(history.history["val_loss"])
    best_val_acc  = max(history.history["val_accuracy"])

    print(f"  Epochs run : {epochs_run}  |  Time: {elapsed:.0f}s")
    print(f"  Best val_loss={best_val_loss:.4f}  val_acc={best_val_acc:.4f}")

    return {
        "name"         : exp.name,
        "seq_length"   : exp.seq_length,
        "lstm_layers"  : str(exp.lstm_layers),
        "params"       : total_params,
        "epochs_run"   : epochs_run,
        "val_loss"     : round(best_val_loss, 4),
        "val_acc"      : round(best_val_acc, 4),
        "train_time_s" : round(elapsed, 1),
    }


# =============================================================================
# Main
# =============================================================================

def main():
    text = load_clean_text()
    print(f"[INFO] Text ready: {len(text):,} chars")

    # Fit ONE tokenizer shared across all experiments
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts([text])
    vocab_size = min(len(tokenizer.word_index) + 1, MAX_WORDS)
    print(f"[INFO] Vocabulary: {vocab_size:,} words")

    results = []
    for exp in EXPERIMENTS:
        result = run_experiment(exp, text, tokenizer, vocab_size)
        results.append(result)

    # ── Print comparison table ──────────────────────────────────────────
    header  = f"\n{'─'*90}\n"
    header += f"{'Experiment':<42} {'seq':>4} {'#params':>8} {'epochs':>6} {'val_loss':>9} {'val_acc':>8} {'time(s)':>8}\n"
    header += f"{'─'*90}"
    rows = []
    for r in results:
        rows.append(
            f"{r['name']:<42} {r['seq_length']:>4} {r['params']:>8,} "
            f"{r['epochs_run']:>6} {r['val_loss']:>9.4f} {r['val_acc']:>8.4f} {r['train_time_s']:>8.1f}"
        )
    table = header + "\n" + "\n".join(rows) + "\n" + "─" * 90

    print(table)

    # ── Analysis notes ──────────────────────────────────────────────────
    best = min(results, key=lambda r: r["val_loss"])
    analysis = f"""
ANALYSIS
========
Best performing experiment : {best['name']}
  → val_loss = {best['val_loss']}  |  val_acc = {best['val_acc']}

Key observations
----------------
• Deeper LSTM stacks (3 layers) typically capture more complex patterns but
  may overfit on small datasets and take significantly longer to train.

• Longer sequences (seq_len=50) give the model more context per step, which
  often improves coherence but increases memory usage quadratically.

• Wider LSTM units (256 neurons) raise model capacity; beneficial when the
  dataset is large enough to support it without overfitting.

• Compact models (1-layer LSTM, seq=20) train fastest and generalise well
  on smaller datasets; a good starting point for rapid iteration.

• Temperature at generation time (0.5–1.0) has a strong effect on output
  quality independent of architecture; always tune this separately.

Recommendation
--------------
Start with the Baseline architecture, verify the pipeline end-to-end,
then scale up layers/units if val_loss is still high after convergence.
"""
    print(analysis)

    # Save results
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/experiment_results.txt", "w") as f:
        f.write("ARCHITECTURE EXPERIMENT RESULTS\n")
        f.write(table + "\n")
        f.write(analysis)

    print("[INFO] Results saved → outputs/experiment_results.txt")


if __name__ == "__main__":
    main()