"""
=============================================================================
LSTM Text Generation - Generative AI Engineer Task
=============================================================================
Dataset  : Shakespeare's Complete Works (Project Gutenberg)
Framework: TensorFlow / Keras
Author   : Generative AI Engineer Candidate
=============================================================================

Pipeline:
  1. Download dataset automatically
  2. Preprocess text (lowercase, remove punctuation, tokenize)
  3. Build input-output sequence pairs
  4. Design LSTM model (Embedding → LSTM × 2 → Dense/Softmax)
  5. Train with Early Stopping + ModelCheckpoint
  6. Generate new text from a seed phrase
=============================================================================
"""

# ── Standard Library ──────────────────────────────────────────────────────
import os
import re
import pickle
import urllib.request
import time

# ── Third-Party ───────────────────────────────────────────────────────────
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# ── Reproducibility ───────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =============================================================================
# CONFIGURATION  ← tweak these to experiment with different architectures
# =============================================================================
CONFIG = {
    # --- Data ---
    "dataset_url": (
        "https://www.gutenberg.org/cache/epub/100/pg100.txt"
    ),
    "data_path"        : "data/shakespeare.txt",
    "max_words"        : 8_000,      # vocabulary cap
    "seq_length"       : 30,         # tokens per input sequence
    "train_split"      : 0.90,       # 90% train, 10% validation

    # --- Model ---
    "embedding_dim"    : 64,
    "lstm_units_1"     : 128,
    "lstm_units_2"     : 64,
    "dropout_rate"     : 0.3,

    # --- Training ---
    "epochs"           : 50,
    "batch_size"       : 128,
    "learning_rate"    : 0.001,
    "patience"         : 5,          # Early Stopping patience

    # --- Generation ---
    "generate_length"  : 100,        # tokens to generate
    "temperature"      : 0.8,        # creativity: 0 = deterministic, 1 = random

    # --- Paths ---
    "checkpoint_path"  : "models/best_model.keras",
    "tokenizer_path"   : "models/tokenizer.pkl",
    "output_path"      : "outputs/generated_text.txt",
}


# =============================================================================
# 1. DATASET LOADING
# =============================================================================

def download_dataset(url: str, save_path: str) -> str:
    """
    Download the dataset from Project Gutenberg if not already cached.
    Returns the raw text string.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if not os.path.exists(save_path):
        print(f"[INFO] Downloading dataset from:\n       {url}")
        urllib.request.urlretrieve(url, save_path)
        print(f"[INFO] Saved to '{save_path}'")
    else:
        print(f"[INFO] Dataset already cached at '{save_path}'")

    with open(save_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Project Gutenberg files have a header/footer — strip them
    start_marker = "*** START OF THE PROJECT GUTENBERG"
    end_marker   = "*** END OF THE PROJECT GUTENBERG"
    if start_marker in text:
        text = text[text.index(start_marker):]
        text = text[text.index("\n") + 1:]   # skip the marker line itself
    if end_marker in text:
        text = text[: text.index(end_marker)]

    print(f"[INFO] Raw text length: {len(text):,} characters")
    return text


# =============================================================================
# 2. PREPROCESSING
# =============================================================================

def preprocess_text(raw_text: str) -> str:
    """
    Clean the raw text:
      • Lowercase everything
      • Remove punctuation (keep only letters, digits, spaces, newlines)
      • Collapse multiple whitespace into a single space
    Returns cleaned text string.
    """
    text = raw_text.lower()
    # Keep letters, digits and basic whitespace; strip everything else
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    print(f"[INFO] Cleaned text length: {len(text):,} characters")
    return text


def build_sequences(text: str, cfg: dict):
    """
    Tokenise the text and build overlapping (input, label) pairs.

    Strategy
    --------
    Slide a window of `seq_length` words across the token list.
    For every window position:
        input  = tokens[i : i + seq_length]   (30 words)
        label  = tokens[i + seq_length]        (next word index)

    Returns
    -------
    X          : np.ndarray, shape (N, seq_length)
    y          : np.ndarray, shape (N, vocab_size)  — one-hot
    tokenizer  : fitted Keras Tokenizer
    vocab_size : int
    """
    tokenizer = Tokenizer(
        num_words=cfg["max_words"],
        oov_token="<OOV>",  # out-of-vocabulary placeholder
    )
    tokenizer.fit_on_texts([text])
    vocab_size = min(len(tokenizer.word_index) + 1, cfg["max_words"])
    print(f"[INFO] Vocabulary size: {vocab_size:,} words")

    # Convert entire text to a sequence of integer indices
    token_list = tokenizer.texts_to_sequences([text])[0]
    print(f"[INFO] Total tokens: {len(token_list):,}")

    seq_len = cfg["seq_length"]
    X_raw, y_raw = [], []

    # Slide window across token list
    for i in range(len(token_list) - seq_len):
        X_raw.append(token_list[i : i + seq_len])
        y_raw.append(token_list[i + seq_len])

    X = np.array(X_raw, dtype=np.int32)
    # One-hot encode labels → shape (N, vocab_size)
    y = to_categorical(y_raw, num_classes=vocab_size)

    print(f"[INFO] Sequences built: X={X.shape}, y={y.shape}")
    return X, y, tokenizer, vocab_size


def train_val_split(X: np.ndarray, y: np.ndarray, split: float):
    """
    Chronological split (no shuffle) to respect temporal ordering.
    """
    cutoff = int(len(X) * split)
    return X[:cutoff], y[:cutoff], X[cutoff:], y[cutoff:]


# =============================================================================
# 3. MODEL DESIGN
# =============================================================================

def build_model(vocab_size: int, cfg: dict) -> tf.keras.Model:
    """
    Architecture
    ────────────
    Input (seq_length integers)
        │
    Embedding(vocab_size, embedding_dim)      ← dense word vectors
        │
    LSTM(lstm_units_1, return_sequences=True) ← captures long-range patterns
        │
    Dropout(dropout_rate)
        │
    LSTM(lstm_units_2)                         ← compresses sequence to vector
        │
    Dropout(dropout_rate)
        │
    Dense(vocab_size, activation='softmax')   ← probability over vocabulary
    """
    model = Sequential(
        [
            Embedding(
                input_dim=vocab_size,
                output_dim=cfg["embedding_dim"],
                input_length=cfg["seq_length"],
                name="embedding",
            ),
            LSTM(
                cfg["lstm_units_1"],
                return_sequences=True,  # pass full sequence to next LSTM
                name="lstm_1",
            ),
            Dropout(cfg["dropout_rate"], name="dropout_1"),
            LSTM(cfg["lstm_units_2"], name="lstm_2"),
            Dropout(cfg["dropout_rate"], name="dropout_2"),
            Dense(vocab_size, activation="softmax", name="output"),
        ],
        name="LSTM_TextGen",
    )

    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        metrics=["accuracy"],
    )
    model.summary()
    return model


# =============================================================================
# 4. TRAINING
# =============================================================================

def train_model(model, X_train, y_train, X_val, y_val, cfg: dict):
    """
    Train with three callbacks:
      • EarlyStopping   — stop when val_loss stops improving (patience=5)
      • ModelCheckpoint — save the best weights automatically
      • ReduceLROnPlateau — halve LR when val_loss plateaus
    """
    os.makedirs(os.path.dirname(cfg["checkpoint_path"]), exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=cfg["patience"],
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=cfg["checkpoint_path"],
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print("\n[INFO] Starting training …")
    t0 = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - t0
    print(f"\n[INFO] Training finished in {elapsed/60:.1f} minutes")
    return history


# =============================================================================
# 5. TEXT GENERATION
# =============================================================================

def sample_with_temperature(predictions: np.ndarray, temperature: float) -> int:
    """
    Sample the next token index using temperature scaling.

    Temperature controls diversity:
      • temperature → 0 : argmax (greedy, repetitive)
      • temperature = 1 : sample from raw model distribution
      • temperature > 1 : more random / creative

    The trick: divide log-probabilities by temperature, re-normalise.
    """
    predictions = np.asarray(predictions, dtype=np.float64)
    # Log-scale → scale → exp → normalise
    log_preds = np.log(predictions + 1e-8) / temperature
    exp_preds = np.exp(log_preds - np.max(log_preds))  # numerically stable
    probs = exp_preds / exp_preds.sum()
    # Draw one sample
    return np.random.choice(len(probs), p=probs)


def generate_text(
    model,
    tokenizer,
    seed_text: str,
    cfg: dict,
    temperature: float | None = None,
) -> str:
    """
    Generate `generate_length` new words starting from `seed_text`.

    Algorithm
    ---------
    1. Tokenise the seed into indices.
    2. Pad/truncate to seq_length.
    3. Predict the next token index (with temperature sampling).
    4. Append the predicted index, slide the window, repeat.
    5. Map all indices back to words.
    """
    if temperature is None:
        temperature = cfg["temperature"]

    # Build a reverse lookup: index → word
    index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}

    # Tokenise seed text
    token_list = tokenizer.texts_to_sequences([seed_text.lower()])[0]
    generated_words = seed_text.split()  # preserve seed in output

    for _ in range(cfg["generate_length"]):
        # Pad sequence to fixed length (left-pad with zeros)
        padded = pad_sequences(
            [token_list],
            maxlen=cfg["seq_length"],
            padding="pre",
            truncating="pre",
        )

        # Predict probability distribution over vocabulary
        preds = model.predict(padded, verbose=0)[0]

        # Sample next token
        next_index = sample_with_temperature(preds, temperature)

        # Append to running sequence
        token_list.append(next_index)
        token_list = token_list[-cfg["seq_length"] :]  # keep window size

        # Decode index to word
        next_word = index_to_word.get(next_index, "<OOV>")
        generated_words.append(next_word)

    return " ".join(generated_words)


# =============================================================================
# 6. MAIN PIPELINE
# =============================================================================

def main():
    cfg = CONFIG

    # ── Step 1: Load Data ─────────────────────────────────────────────────
    raw_text = download_dataset(cfg["dataset_url"], cfg["data_path"])

    # ── Step 2: Preprocess ────────────────────────────────────────────────
    clean_text = preprocess_text(raw_text)
    # Use a manageable subset for faster iteration (remove slice for full run)
    # Comment out the next line to train on the entire dataset
    clean_text = clean_text[:500_000]   # first 500k characters

    X, y, tokenizer, vocab_size = build_sequences(clean_text, cfg)
    X_train, y_train, X_val, y_val = train_val_split(X, y, cfg["train_split"])
    print(
        f"[INFO] Train: {len(X_train):,} sequences | "
        f"Val: {len(X_val):,} sequences"
    )

    # Save tokenizer for later inference
    os.makedirs("models", exist_ok=True)
    with open(cfg["tokenizer_path"], "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"[INFO] Tokenizer saved → '{cfg['tokenizer_path']}'")

    # ── Step 3: Build Model ───────────────────────────────────────────────
    model = build_model(vocab_size, cfg)

    # ── Step 4: Train ─────────────────────────────────────────────────────
    history = train_model(model, X_train, y_train, X_val, y_val, cfg)

    # ── Step 5: Generate Text ─────────────────────────────────────────────
    seeds = [
        "to be or not to be",
        "shall i compare thee",
        "all the world",
        "what a piece of work",
        "now is the winter",
    ]

    os.makedirs("outputs", exist_ok=True)
    output_lines = ["=" * 70, "GENERATED TEXT SAMPLES", "=" * 70, ""]

    temperatures = [0.5, 0.8, 1.0]

    for seed in seeds:
        output_lines.append(f"SEED: \"{seed}\"")
        output_lines.append("-" * 50)
        for temp in temperatures:
            generated = generate_text(model, tokenizer, seed, cfg, temperature=temp)
            output_lines.append(f"[temperature={temp}]")
            output_lines.append(generated)
            output_lines.append("")
        output_lines.append("=" * 70)
        output_lines.append("")

    # Write outputs to file
    output_text = "\n".join(output_lines)
    with open(cfg["output_path"], "w", encoding="utf-8") as f:
        f.write(output_text)
    print(f"\n[INFO] Generated text saved → '{cfg['output_path']}'")
    print("\n" + output_text[:2000])  # preview in console


if __name__ == "__main__":
    main()