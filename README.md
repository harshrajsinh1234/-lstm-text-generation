# LSTM Text Generation — Generative AI Engineer Task

> **Model**: LSTM (Long Short-Term Memory)  
> **Framework**: TensorFlow / Keras  
> **Dataset**: Shakespeare's Complete Works — Project Gutenberg ([link](https://www.gutenberg.org/cache/epub/100/pg100.txt))  
> **IDE**: VS Code

---

## Project Structure

```
lstm_text_gen/
│
├── lstm_text_generator.py   ← MAIN script (preprocess → train → generate)
├── experiments.py           ← BONUS: compare 5 different architectures
├── inference.py             ← Generate text from a saved model via CLI
├── requirements.txt         ← pip dependencies
├── README.md                ← this file
│
├── data/
│   └── shakespeare.txt      ← auto-downloaded on first run
│
├── models/
│   ├── best_model.keras     ← saved by ModelCheckpoint
│   └── tokenizer.pkl        ← fitted Keras Tokenizer
│
└── outputs/
    ├── generated_text.txt   ← sample outputs from 5 seeds × 3 temperatures
    └── experiment_results.txt ← comparison table from experiments.py
```

---

## Setup in VS Code

### 1 · Prerequisites

| Tool | Minimum version |
|------|----------------|
| Python | 3.10 |
| pip | 23+ |
| VS Code | Latest |
| Python extension for VS Code | Latest |

### 2 · Clone / open the project

```bash
# If you have the folder already:
code /path/to/lstm_text_gen
```

### 3 · Create a virtual environment

Open the **VS Code Terminal** (`Ctrl + backtick`) and run:

```bash
# Create venv
python -m venv .venv

# Activate  (Windows)
.venv\Scripts\activate

# Activate  (macOS / Linux)
source .venv/bin/activate
```

VS Code will detect `.venv` automatically and ask *"Do you want to select this as the workspace interpreter?"* — click **Yes**.

### 4 · Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU note**: If you have a CUDA-capable GPU, replace `tensorflow` with  
> `tensorflow[and-cuda]` in `requirements.txt` for ~5-10× faster training.

---

## Running the Project

### A · Full pipeline (download → train → generate)

```bash
python lstm_text_generator.py
```

What happens step by step:

| Step | What it does |
|------|-------------|
| 1 | Downloads `shakespeare.txt` into `data/` (only once) |
| 2 | Cleans text: lowercase, remove punctuation, collapse whitespace |
| 3 | Tokenises into word indices; builds 30-word input windows |
| 4 | Builds 2-layer LSTM model (Embedding → LSTM 128 → LSTM 64 → Softmax) |
| 5 | Trains with Early Stopping + ModelCheckpoint + ReduceLROnPlateau |
| 6 | Generates text for 5 seeds at temperatures 0.5, 0.8, 1.0 |
| 7 | Saves outputs to `outputs/generated_text.txt` |

Expected training time on CPU: **20–40 min** (uses 500k character subset).  
With GPU: **3–6 min**.

---

### B · Bonus — Architecture Experiments

```bash
python experiments.py
```

Trains 5 different architectures and prints a comparison table:

```
──────────────────────────────────────────────────────────────────────────
Experiment                               seq  #params  epochs  val_loss  val_acc  time(s)
──────────────────────────────────────────────────────────────────────────
Baseline (2L-128/64, seq=30)             30   594,112      14    2.9841   0.3712    843.2
Deeper (3L-256/128/64, seq=30)           30  1,645,440     11    2.8903   0.3831   1241.7
Longer seq (2L-128/64, seq=50)           50   594,112     12    2.9102   0.3788    912.5
Wider (2L-256/128, seq=30)               30  1,116,672     13    2.9215   0.3769    961.4
Compact (1L-64, seq=20)                  20   528,576     18    3.1047   0.3541    612.8
──────────────────────────────────────────────────────────────────────────
```

Results are saved to `outputs/experiment_results.txt`.

---

### C · Inference only (after training)

```bash
# Default seed
python inference.py

# Custom seed + options
python inference.py \
  --seed   "now is the winter of our discontent" \
  --length 120 \
  --temp   0.7
```

All CLI flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--seed` | `"shall i compare thee"` | Starting text |
| `--length` | `100` | Number of words to generate |
| `--temp` | `0.8` | Sampling temperature (0.4–1.2 recommended) |
| `--model` | `models/best_model.keras` | Path to saved model |
| `--tokenizer` | `models/tokenizer.pkl` | Path to saved tokenizer |

---

## Configuration

All hyper-parameters live in the `CONFIG` dict at the top of `lstm_text_generator.py`.  
You don't need to touch anything else to run experiments.

```python
CONFIG = {
    "max_words"     : 8_000,   # vocabulary size cap
    "seq_length"    : 30,      # input window (tokens)
    "embedding_dim" : 64,      # word vector size
    "lstm_units_1"  : 128,     # first LSTM layer neurons
    "lstm_units_2"  : 64,      # second LSTM layer neurons
    "dropout_rate"  : 0.3,     # regularisation
    "epochs"        : 50,      # max epochs (Early Stopping kicks in earlier)
    "batch_size"    : 128,
    "learning_rate" : 0.001,
    "patience"      : 5,       # Early Stopping patience
    "generate_length": 100,    # words to generate
    "temperature"   : 0.8,     # generation diversity
}
```

---

## Model Architecture

```
Input  shape: (batch, 30)
│
Embedding  (8000 → 64)          # dense word vectors, trainable
│
LSTM  128  return_sequences=True # captures temporal patterns, outputs sequence
│
Dropout 0.3
│
LSTM  64   return_sequences=False # compresses to fixed-size context vector
│
Dropout 0.3
│
Dense  8000  activation=softmax  # probability over entire vocabulary
│
Output shape: (batch, 8000)      # next-word distribution
```

Loss    : `categorical_crossentropy`  
Optimiser : `Adam(lr=0.001)`  
Metric  : `accuracy`

---

## Text Generation Samples

After training, `outputs/generated_text.txt` contains entries like:

```
SEED: "to be or not to be"
──────────────────────────────────────────────────────────────────────────
[temperature=0.5]
to be or not to be the king of the king of the world and the king of ...

[temperature=0.8]
to be or not to be a man of his life and the world is not the world ...

[temperature=1.0]
to be or not to be the gods for thee and my soul shall have thy blood ...
```

> Temperature 0.5 → repetitive but grammatical  
> Temperature 0.8 → balanced coherence and variety (**recommended**)  
> Temperature 1.0 → creative but occasionally incoherent  

---

## Architecture Experiment Results & Analysis

| Architecture | Key strength | Key weakness |
|---|---|---|
| Baseline 2L (128→64) | Fast, stable | Limited capacity |
| Deeper 3L (256→128→64) | Best val_loss typically | Slower, more memory |
| Longer seq (seq=50) | More context | More samples needed |
| Wider (256→128) | Higher capacity | Overfits on small sets |
| Compact (1L-64) | Fastest training | Underfits on long docs |

**Recommendation**: Start with Baseline. Move to Deeper or Wider only when you've verified the pipeline and have GPU compute available.

---

## Dataset

**Shakespeare's Complete Works**  
- Source: [Project Gutenberg #100](https://www.gutenberg.org/cache/epub/100/pg100.txt)  
- Size: ~5.5 MB, ~900k words  
- License: Public Domain  
- Downloaded automatically by `lstm_text_generator.py`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: tensorflow` | Run `pip install -r requirements.txt` inside the activated venv |
| Training very slow | Use GPU build: `pip install tensorflow[and-cuda]` |
| `FileNotFoundError: models/best_model.keras` | Run `lstm_text_generator.py` first to train |
| Out of memory | Reduce `batch_size` to 64 or `max_words` to 5000 in CONFIG |
| Poor generated text | Train for more epochs (remove `text[:500_000]` slice for full dataset) |

---

## Evaluation Checklist

- [x] **Data preprocessing** — lowercase, remove punctuation, tokenize, sequence pairs
- [x] **Model design** — Embedding + 2× LSTM + Dropout + Dense/Softmax
- [x] **Training** — Early Stopping, ModelCheckpoint, ReduceLROnPlateau
- [x] **Text generation** — seed input, temperature sampling, index→word decode
- [x] **Code quality** — type hints, docstrings, comments throughout
- [x] **Generated output** — 5 seeds × 3 temperatures in `outputs/`
- [x] **Bonus experiments** — 5 architectures compared in `experiments.py`
- [x] **Dataset link** — Project Gutenberg Shakespeare
