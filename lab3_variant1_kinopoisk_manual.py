# %% [markdown]
# # Лабораторная работа №3 — Вариант 1 (Kinopoisk)

# %%
# !pip install -q torch transformers datasets scikit-learn umap-learn matplotlib seaborn pandas numpy tqdm scipy sentencepiece

# %%
import gc
import os
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import umap
from datasets import DatasetDict, concatenate_datasets, load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

warnings.filterwarnings("ignore")

# %%
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_TOTAL_SAMPLES = None
UMAP_SAMPLE_SIZE = 4000
LOCAL_DATA_PATH = None

OUTPUT_DIR = Path("lab3_var1_manual_outputs")
CACHE_DIR = OUTPUT_DIR / "embeddings_cache"
PLOTS_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
sns.set_theme(style="whitegrid", palette="Set2")

# %% [markdown]
# ## 1. Загрузка данных

# %%
def load_kinopoisk_dataset(local_path: str | None = None) -> pd.DataFrame:
    if local_path is not None and os.path.exists(local_path):
        if local_path.endswith(".csv"):
            df = pd.read_csv(local_path)
        elif local_path.endswith((".jsonl", ".json")):
            df = pd.read_json(local_path, lines=local_path.endswith(".jsonl"))
        else:
            df = pd.read_parquet(local_path)
    else:
        ds = None
        for repo, kwargs in [
            ("blinoff/kinopoisk", {"revision": "refs/convert/parquet"}),
            ("blinoff/kinopoisk", {}),
            ("blinoff/kinopoisk", {"trust_remote_code": True}),
            ("MonoHime/ru_kinopoisk_reviews", {}),
        ]:
            try:
                ds = load_dataset(repo, **kwargs)
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Не удалось загрузить датасет Kinopoisk.")
        if isinstance(ds, DatasetDict):
            parts = [ds[s] for s in ds.keys()]
            ds = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        df = ds.to_pandas()

    text_col = next(c for c in ["content", "text", "review", "comment", "body"] if c in df.columns)
    label_col = next(c for c in ["grade3", "label", "sentiment", "target", "class"] if c in df.columns)
    return pd.DataFrame({"text": df[text_col], "raw_label": df[label_col]})


raw_df = load_kinopoisk_dataset(LOCAL_DATA_PATH)

LABEL_MAPPING = {
    "Bad": 0, "bad": 0, "negative": 0, "Negative": 0, "neg": 0, 0: 0, "0": 0,
    "Neutral": 1, "neutral": 1, "neu": 1, 1: 1, "1": 1,
    "Good": 2, "good": 2, "positive": 2, "Positive": 2, "pos": 2, 2: 2, "2": 2,
}
ID2LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}
CLASS_NAMES = [ID2LABEL[0], ID2LABEL[1], ID2LABEL[2]]

raw_df["label"] = raw_df["raw_label"].map(LABEL_MAPPING)
raw_df = raw_df.dropna(subset=["label"]).copy()
raw_df["label"] = raw_df["label"].astype(int)
raw_df["label_name"] = raw_df["label"].map(ID2LABEL)

# %% [markdown]
# ## 2. EDA

# %%
raw_df["text"] = raw_df["text"].fillna("").astype(str).str.strip()
n_initial = len(raw_df)
n_empty = int((raw_df["text"].str.len() == 0).sum())
n_dups = int(raw_df.duplicated(subset=["text"]).sum())

df = raw_df[raw_df["text"].str.len() > 0].drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
if MAX_TOTAL_SAMPLES is not None and len(df) > MAX_TOTAL_SAMPLES:
    df, _ = train_test_split(df, train_size=MAX_TOTAL_SAMPLES, stratify=df["label"], random_state=RANDOM_STATE)
    df = df.reset_index(drop=True)

df["char_len"] = df["text"].str.len()
df["word_len"] = df["text"].str.split().str.len()

class_counts = df["label_name"].value_counts().reindex(CLASS_NAMES)
class_pct = (class_counts / len(df) * 100).round(2)

print(f"Строк: {n_initial} -> после очистки: {len(df)} (пустых: {n_empty}, дубликатов: {n_dups})")
print("Классы:", dict(zip(CLASS_NAMES, [f"{c} ({p}%)" for c, p in zip(class_counts, class_pct)])))
print("Слов в тексте: min={}, median={}, mean={:.1f}, p95={:.0f}, max={}".format(
    df["word_len"].min(), df["word_len"].median(), df["word_len"].mean(),
    df["word_len"].quantile(0.95), df["word_len"].max()
))
print("Тексты > 350 слов (%):", round((df["word_len"] > 350).mean() * 100, 2))
print("HTML (%):", round(df["text"].str.contains(r"<[^>]+>", regex=True).mean() * 100, 2),
      "| Латиница (%):", round(df["text"].str.contains(r"[A-Za-z]", regex=True).mean() * 100, 2),
      "| Цифры (%):", round(df["text"].str.contains(r"\d", regex=True).mean() * 100, 2))

# %%
colors = ["#e74c3c", "#f39c12", "#2ecc71"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

bars = axes[0].bar(class_counts.index, class_counts.values, color=colors, edgecolor="black")
axes[0].set_title("Распределение классов")
axes[0].set_ylabel("Количество")
for bar, pct in zip(bars, class_pct.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{int(bar.get_height())} ({pct}%)",
                 ha="center", va="bottom", fontsize=9)
axes[0].set_ylim(0, class_counts.max() * 1.15)

clip_max = int(df["word_len"].quantile(0.99))
axes[1].hist(df["word_len"].clip(upper=clip_max), bins=50, color="#3498db", edgecolor="white")
axes[1].axvline(df["word_len"].median(), color="red", linestyle="--", label=f"Медиана: {df['word_len'].median():.0f}")
axes[1].axvline(350, color="purple", linestyle=":", label="~512 токенов")
axes[1].set_title("Длина текстов (слова)")
axes[1].set_xlabel("Слова")
axes[1].set_ylabel("Частота")
axes[1].legend()

sns.boxplot(data=df, x="label_name", y="word_len", order=CLASS_NAMES, palette=colors, ax=axes[2], showfliers=False)
axes[2].set_title("Длина текстов по классам")
axes[2].set_xlabel("Класс")
axes[2].set_ylabel("Слова")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_eda.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
RU_STOPWORDS = [
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все", "она",
    "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее",
    "мне", "было", "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "когда", "даже",
    "ну", "ли", "если", "уже", "или", "ни", "быть", "был", "до", "вас", "там", "потом",
    "себя", "ничего", "может", "они", "тут", "где", "есть", "надо", "для", "мы", "тебя",
    "их", "чем", "была", "сам", "без", "чего", "раз", "тоже", "будет", "кто", "этот",
    "того", "потому", "этого", "какой", "совсем", "здесь", "этом", "один", "почти", "мой",
    "чтобы", "были", "можно", "при", "два", "об", "хоть", "после", "больше", "тот", "через",
    "эти", "нас", "про", "много", "эту", "такой", "более", "конечно", "это", "очень",
    "просто", "фильм", "фильма", "фильме", "фильму", "кино", "сюжет",
]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for idx, lbl in enumerate([0, 1, 2]):
    vec = CountVectorizer(ngram_range=(2, 2), stop_words=RU_STOPWORDS, min_df=5, max_features=10000)
    X_ng = vec.fit_transform(df.loc[df["label"] == lbl, "text"])
    freqs = np.asarray(X_ng.sum(axis=0)).ravel()
    terms = np.array(vec.get_feature_names_out())
    top_idx = freqs.argsort()[::-1][:10]
    axes[idx].barh(terms[top_idx][::-1], freqs[top_idx][::-1], color=colors[idx], edgecolor="black")
    axes[idx].set_title(f"Топ-10 биграмм: {ID2LABEL[lbl]}")
    axes[idx].set_xlabel("Частота")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_eda_ngrams.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
train_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_STATE)
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)
y_train = train_df["label"].values
y_test = test_df["label"].values
print(f"Train: {len(train_df)}, Test: {len(test_df)}")

# %% [markdown]
# ## 3. Эмбеддинги (PyTorch + transformers)

# %%
def manual_cls_pooling(last_hidden_state: torch.Tensor) -> torch.Tensor:
    return last_hidden_state[:, 0, :]


def manual_mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask_exp = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    return torch.sum(last_hidden_state.float() * mask_exp, dim=1) / torch.clamp(mask_exp.sum(dim=1), min=1e-9)


def manual_l2_normalize(embeddings: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return embeddings / torch.sqrt(torch.sum(embeddings ** 2, dim=1, keepdim=True)).clamp(min=eps)


def load_hf_model_manual(spec: dict, device: torch.device):
    dtype = torch.float32
    if device.type == "cuda":
        if spec["dtype"] == "fp16":
            dtype = torch.float16
        elif spec["dtype"] == "bf16_safe":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(spec["hf_name"])
    if spec["arch"] == "t5_encoder":
        model = T5EncoderModel.from_pretrained(spec["hf_name"], torch_dtype=dtype)
    else:
        model = AutoModel.from_pretrained(spec["hf_name"], torch_dtype=dtype)
    model.to(device)
    model.eval()
    return tokenizer, model


def build_dynamic_batches(sorted_texts: list[str], max_batch_size: int, max_seq_len: int, token_budget: int) -> list[list[str]]:
    batches, cur_batch, cur_max = [], [], 0
    for text in sorted_texts:
        est = min(max_seq_len, max(16, int(len(text) / 2.5) + 8))
        new_max = max(cur_max, est)
        if cur_batch and (len(cur_batch) >= max_batch_size or new_max * (len(cur_batch) + 1) > token_budget):
            batches.append(cur_batch)
            cur_batch = [text]
            cur_max = est
        else:
            cur_batch.append(text)
            cur_max = new_max
    if cur_batch:
        batches.append(cur_batch)
    return batches


@torch.no_grad()
def manual_encode_texts(
    texts: list[str],
    tokenizer,
    model,
    pooling_type: str,
    max_seq_len: int,
    batch_size: int,
    token_budget: int,
    device: torch.device,
    prefix: str = "",
    desc: str = "Encoding",
) -> np.ndarray:
    prefixed = [prefix + t for t in texts] if prefix else texts
    sort_order = np.argsort([len(t) for t in prefixed])
    sorted_texts = [prefixed[i] for i in sort_order]
    batches = build_dynamic_batches(sorted_texts, batch_size, max_seq_len, token_budget)

    def _run_chunk(chunk_texts: list[str]) -> np.ndarray:
        enc = tokenizer(chunk_texts, padding=True, truncation=True, max_length=max_seq_len, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
        emb = manual_cls_pooling(hidden).float() if pooling_type == "cls" else manual_mean_pooling(hidden, mask)
        return manual_l2_normalize(emb).cpu().numpy()

    def _forward_safe(chunk_texts: list[str]) -> np.ndarray:
        try:
            return _run_chunk(chunk_texts)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if len(chunk_texts) == 1:
                raise
            mid = len(chunk_texts) // 2
            return np.vstack([_forward_safe(chunk_texts[:mid]), _forward_safe(chunk_texts[mid:])])

    out = [_forward_safe(b) for b in tqdm(batches, desc=desc, leave=False)]
    sorted_embs = np.vstack(out).astype(np.float32)
    restored = np.empty_like(sorted_embs)
    restored[sort_order] = sorted_embs
    return restored

# %%
MODEL_SPECS = [
    {
        "key": "rubert_tiny2",
        "display_name": "RuBERT-tiny2",
        "hf_name": "cointegrated/rubert-tiny2",
        "arch": "bert",
        "pooling": "cls",
        "prefix": "",
        "max_seq_length": 2048,
        "batch_size_cuda": 128,
        "batch_size_cpu": 32,
        "token_budget_cuda": 10240,
        "token_budget_cpu": 4096,
        "dtype": "fp16",
    },
    {
        "key": "multilingual_e5_small",
        "display_name": "Multilingual E5-small",
        "hf_name": "intfloat/multilingual-e5-small",
        "arch": "bert",
        "pooling": "mean",
        "prefix": "query: ",
        "max_seq_length": 512,
        "batch_size_cuda": 128,
        "batch_size_cpu": 32,
        "token_budget_cuda": 16384,
        "token_budget_cpu": 4096,
        "dtype": "fp16",
    },
    {
        "key": "frida",
        "display_name": "FRIDA",
        "hf_name": "ai-forever/FRIDA",
        "arch": "t5_encoder",
        "pooling": "cls",
        "prefix": "categorize_sentiment: ",
        "max_seq_length": 512,
        "batch_size_cuda": 32,
        "batch_size_cpu": 8,
        "token_budget_cuda": 8192,
        "token_budget_cpu": 2048,
        "dtype": "bf16_safe",
    },
]


def get_embeddings_with_profiling(spec: dict, train_texts: list[str], test_texts: list[str], device: torch.device, use_cache: bool = True):
    key = spec["key"]
    cache_tr = CACHE_DIR / f"{key}_train_{len(train_texts)}.npy"
    cache_te = CACHE_DIR / f"{key}_test_{len(test_texts)}.npy"
    cache_meta = CACHE_DIR / f"{key}_meta_{len(train_texts)}_{len(test_texts)}.npy"

    if use_cache and cache_tr.exists() and cache_te.exists() and cache_meta.exists():
        print(f"[{spec['display_name']}] Загружено из кэша")
        return np.load(cache_tr), np.load(cache_te), np.load(cache_meta, allow_pickle=True).item()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tokenizer, model = load_hf_model_manual(spec, device)
    load_time = time.perf_counter() - t0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    bs = spec["batch_size_cuda"] if device.type == "cuda" else spec["batch_size_cpu"]
    budget = spec["token_budget_cuda"] if device.type == "cuda" else spec["token_budget_cpu"]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_tr = time.perf_counter()
    X_train = manual_encode_texts(
        train_texts, tokenizer, model, spec["pooling"], spec["max_seq_length"],
        bs, budget, device, prefix=spec["prefix"], desc=f"{spec['display_name']} train"
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    tr_time = time.perf_counter() - t_tr

    t_te = time.perf_counter()
    X_test = manual_encode_texts(
        test_texts, tokenizer, model, spec["pooling"], spec["max_seq_length"],
        bs, budget, device, prefix=spec["prefix"], desc=f"{spec['display_name']} test"
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    te_time = time.perf_counter() - t_te

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    assert not np.isnan(X_train).any() and not np.isnan(X_test).any()

    total_time = tr_time + te_time
    total_texts = len(train_texts) + len(test_texts)
    meta = {
        "model_key": key,
        "display_name": spec["display_name"],
        "params_M": round(params_m, 2),
        "emb_dim": int(X_train.shape[1]),
        "load_time_s": round(load_time, 2),
        "total_embed_time_s": round(total_time, 2),
        "speed_texts_per_sec": round(total_texts / total_time, 2),
        "peak_vram_mb": round(peak_vram, 1),
    }

    np.save(cache_tr, X_train)
    np.save(cache_te, X_test)
    np.save(cache_meta, meta)

    del model, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[{spec['display_name']}] dim={meta['emb_dim']}, время={meta['total_embed_time_s']}с, скорость={meta['speed_texts_per_sec']} т/с, VRAM={meta['peak_vram_mb']} МБ")
    return X_train, X_test, meta


embeddings_store = {}
train_texts_list = train_df["text"].tolist()
test_texts_list = test_df["text"].tolist()

for spec in MODEL_SPECS:
    X_tr, X_te, meta = get_embeddings_with_profiling(spec, train_texts_list, test_texts_list, DEVICE, use_cache=True)
    embeddings_store[spec["key"]] = {"spec": spec, "X_train": X_tr, "X_test": X_te, "meta": meta}

embed_summary_df = pd.DataFrame([v["meta"] for v in embeddings_store.values()])

# %% [markdown]
# ## 4. Логистическая регрессия (NumPy с нуля)

# %%
class CustomMultinomialLogisticRegression:
    def __init__(self, n_classes=3, reg_lambda=1e-4, lr=0.05, lr_min=1e-4, epochs=60, batch_size=256, random_state=42):
        self.n_classes = n_classes
        self.reg_lambda = reg_lambda
        self.lr = lr
        self.lr_min = lr_min
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.W = None
        self.b = None
        self.loss_history = []

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _one_hot(self, y: np.ndarray) -> np.ndarray:
        return np.eye(self.n_classes, dtype=np.float32)[y]

    def compute_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        probs = self.predict_proba(X)
        Y = self._one_hot(y)
        return float(-np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1)) + 0.5 * self.reg_lambda * np.sum(self.W ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        self.W = np.zeros((n_features, self.n_classes), dtype=np.float32)
        self.b = np.zeros((1, self.n_classes), dtype=np.float32)
        self.loss_history = []

        m_W, v_W = np.zeros_like(self.W), np.zeros_like(self.W)
        m_b, v_b = np.zeros_like(self.b), np.zeros_like(self.b)
        beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
        Y_all = self._one_hot(y)

        for epoch in range(self.epochs):
            lr_t = self.lr_min + 0.5 * (self.lr - self.lr_min) * (1.0 + np.cos(np.pi * epoch / max(1, self.epochs - 1)))
            perm = rng.permutation(n_samples)
            loss_sum, n_batches = 0.0, 0

            for start in range(0, n_samples, self.batch_size):
                idx = perm[start:start + self.batch_size]
                Xb, Yb = X[idx], Y_all[idx]
                bs = len(idx)

                probs = self._softmax(Xb @ self.W + self.b)
                loss_sum += float(-np.mean(np.sum(Yb * np.log(probs + 1e-12), axis=1)) + 0.5 * self.reg_lambda * np.sum(self.W ** 2))
                n_batches += 1

                diff = (probs - Yb) / bs
                grad_W = Xb.T @ diff + self.reg_lambda * self.W
                grad_b = np.sum(diff, axis=0, keepdims=True)

                step += 1
                m_W = beta1 * m_W + (1.0 - beta1) * grad_W
                v_W = beta2 * v_W + (1.0 - beta2) * (grad_W ** 2)
                self.W -= lr_t * (m_W / (1.0 - beta1 ** step)) / (np.sqrt(v_W / (1.0 - beta2 ** step)) + eps)

                m_b = beta1 * m_b + (1.0 - beta1) * grad_b
                v_b = beta2 * v_b + (1.0 - beta2) * (grad_b ** 2)
                self.b -= lr_t * (m_b / (1.0 - beta1 ** step)) / (np.sqrt(v_b / (1.0 - beta2 ** step)) + eps)

            self.loss_history.append(loss_sum / max(1, n_batches))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def manual_stratified_kfold(y: np.ndarray, n_splits: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        for i, chunk in enumerate(np.array_split(cls_idx, n_splits)):
            folds[i].append(chunk)
    folds = [np.concatenate(f) for f in folds]
    return [(np.concatenate([folds[j] for j in range(n_splits) if j != i]), folds[i]) for i in range(n_splits)]


def check_gradients() -> float:
    rng = np.random.default_rng(0)
    Xc = rng.normal(size=(10, 6)).astype(np.float64)
    yc = rng.integers(0, 3, size=10)
    c = CustomMultinomialLogisticRegression(n_classes=3, reg_lambda=1e-2)
    c.W = rng.normal(size=(6, 3)).astype(np.float64)
    c.b = rng.normal(size=(1, 3)).astype(np.float64)
    Yc = c._one_hot(yc).astype(np.float64)
    g_an = Xc.T @ ((c._softmax(Xc @ c.W + c.b) - Yc) / len(Xc)) + c.reg_lambda * c.W
    g_num = np.zeros_like(c.W)
    eps = 1e-6
    for i in range(c.W.shape[0]):
        for j in range(c.W.shape[1]):
            old = c.W[i, j]
            c.W[i, j] = old + eps
            lp = c.compute_loss(Xc, yc)
            c.W[i, j] = old - eps
            lm = c.compute_loss(Xc, yc)
            c.W[i, j] = old
            g_num[i, j] = (lp - lm) / (2 * eps)
    err = float(np.max(np.abs(g_an - g_num)))
    assert err < 1e-5
    return err


grad_check_err = check_gradients()
print(f"Gradient check error: {grad_check_err:.2e}")

# %%
LAMBDA_GRID = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3]
cv_splits = manual_stratified_kfold(y_train, n_splits=3, seed=RANDOM_STATE)
lr_results = {}

for key, data in embeddings_store.items():
    name = data["meta"]["display_name"]
    X_tr, X_te = data["X_train"], data["X_test"]

    best_lam, best_cv_f1 = LAMBDA_GRID[0], -1.0
    for lam in LAMBDA_GRID:
        fold_f1s = []
        for tr_idx, val_idx in cv_splits:
            clf_cv = CustomMultinomialLogisticRegression(reg_lambda=lam, epochs=40, random_state=RANDOM_STATE)
            clf_cv.fit(X_tr[tr_idx], y_train[tr_idx])
            fold_f1s.append(f1_score(y_train[val_idx], clf_cv.predict(X_tr[val_idx]), average="macro"))
        mean_f1 = float(np.mean(fold_f1s))
        if mean_f1 > best_cv_f1:
            best_cv_f1, best_lam = mean_f1, lam

    t0 = time.perf_counter()
    clf = CustomMultinomialLogisticRegression(reg_lambda=best_lam, epochs=60, random_state=RANDOM_STATE)
    clf.fit(X_tr, y_train)
    lr_train_time = time.perf_counter() - t0

    y_proba = clf.predict_proba(X_te)
    y_pred = np.argmax(y_proba, axis=1)

    lr_results[key] = {
        "display_name": name,
        "best_lambda": best_lam,
        "lr_train_time_s": round(lr_train_time, 3),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "roc_auc_ovr": round(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"), 4),
        "loss_history": clf.loss_history,
        "clf": clf,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "cm": confusion_matrix(y_test, y_pred),
        "cm_norm": confusion_matrix(y_test, y_pred, normalize="true"),
    }
    print(f"[{name}] lambda={best_lam} | Acc={lr_results[key]['accuracy']} | F1-macro={lr_results[key]['f1_macro']} | AUC={lr_results[key]['roc_auc_ovr']}")

# %%
# Кривые обучения и матрицы ошибок
fig, ax = plt.subplots(figsize=(7, 4))
for key, res in lr_results.items():
    ax.plot(range(1, len(res["loss_history"]) + 1), res["loss_history"], linewidth=2, label=res["display_name"])
ax.set_title("Loss по эпохам")
ax.set_xlabel("Эпоха")
ax.set_ylabel("Loss")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_loss.png", dpi=150, bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for col_idx, (key, res) in enumerate(lr_results.items()):
    sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0, col_idx], cbar=False)
    axes[0, col_idx].set_title(f"{res['display_name']} (Acc={res['accuracy']}, F1={res['f1_macro']})")
    axes[0, col_idx].set_xlabel("Предсказано")
    axes[0, col_idx].set_ylabel("Истина")

    sns.heatmap(res["cm_norm"], annot=True, fmt=".2%", cmap="YlGnBu", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1, col_idx], cbar=False, vmin=0, vmax=1)
    axes[1, col_idx].set_title(f"{res['display_name']} (доли)")
    axes[1, col_idx].set_xlabel("Предсказано")
    axes[1, col_idx].set_ylabel("Истина")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Разделимость классов (UMAP)

# %%
if len(test_df) > UMAP_SAMPLE_SIZE:
    umap_idx, _ = train_test_split(np.arange(len(test_df)), train_size=UMAP_SAMPLE_SIZE, stratify=y_test, random_state=RANDOM_STATE)
else:
    umap_idx = np.arange(len(test_df))

y_umap = y_test[umap_idx]
separability_metrics = []
umap_projections = {}

for key, data in embeddings_store.items():
    name = data["meta"]["display_name"]
    X_sub = data["X_test"][umap_idx]
    sil = silhouette_score(X_sub, y_umap, metric="cosine")
    ch = calinski_harabasz_score(X_sub, y_umap)
    db = davies_bouldin_score(X_sub, y_umap)
    X_2d = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, metric="cosine", random_state=RANDOM_STATE).fit_transform(X_sub)
    umap_projections[key] = X_2d
    separability_metrics.append({
        "model_key": key,
        "silhouette_cos": round(float(sil), 4),
        "calinski_harabasz": round(float(ch), 2),
        "davies_bouldin": round(float(db), 4),
    })

sep_df = pd.DataFrame(separability_metrics)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
palette = {0: "#e74c3c", 1: "#f39c12", 2: "#2ecc71"}

for col_idx, (key, data) in enumerate(embeddings_store.items()):
    name = data["meta"]["display_name"]
    X_2d = umap_projections[key]
    sil = sep_df.loc[sep_df["model_key"] == key, "silhouette_cos"].values[0]
    is_err = (lr_results[key]["y_pred"][umap_idx] != y_umap)

    for lbl in [0, 1, 2]:
        m = (y_umap == lbl)
        axes[0, col_idx].scatter(X_2d[m, 0], X_2d[m, 1], c=palette[lbl], label=ID2LABEL[lbl], s=10, alpha=0.55)
    axes[0, col_idx].set_title(f"{name} — UMAP (Sil={sil})")
    axes[0, col_idx].set_xlabel("UMAP-1")
    axes[0, col_idx].set_ylabel("UMAP-2")
    axes[0, col_idx].legend(markerscale=2, fontsize=8)

    axes[1, col_idx].scatter(X_2d[~is_err, 0], X_2d[~is_err, 1], c="#95a5a6", label="Верно", s=8, alpha=0.35)
    axes[1, col_idx].scatter(X_2d[is_err, 0], X_2d[is_err, 1], c="#8e44ad", label=f"Ошибка ({is_err.sum()})", s=16, alpha=0.75, marker="x")
    axes[1, col_idx].set_title(f"{name} — UMAP (ошибки)")
    axes[1, col_idx].set_xlabel("UMAP-1")
    axes[1, col_idx].set_ylabel("UMAP-2")
    axes[1, col_idx].legend(markerscale=1.5, fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_umap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Сравнение моделей и анализ ошибок

# %%
lr_summary_df = pd.DataFrame([
    {
        "model_key": k,
        "best_lambda": v["best_lambda"],
        "lr_train_time_s": v["lr_train_time_s"],
        "accuracy": v["accuracy"],
        "f1_macro": v["f1_macro"],
        "f1_weighted": v["f1_weighted"],
        "roc_auc_ovr": v["roc_auc_ovr"],
    }
    for k, v in lr_results.items()
])

full_comparison_df = embed_summary_df.merge(lr_summary_df, on="model_key").merge(sep_df, on="model_key")
full_comparison_df.to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
names = full_comparison_df["display_name"].tolist()
x = np.arange(len(names))
w = 0.25

axes[0].bar(x - w, full_comparison_df["accuracy"], w, label="Accuracy", color="#3498db")
axes[0].bar(x, full_comparison_df["f1_macro"], w, label="F1-macro", color="#2ecc71")
axes[0].bar(x + w, full_comparison_df["roc_auc_ovr"], w, label="ROC-AUC", color="#9b59b6")
axes[0].set_xticks(x)
axes[0].set_xticklabels(names, rotation=10)
axes[0].set_ylim(max(0.4, full_comparison_df["f1_macro"].min() - 0.1), 1.0)
axes[0].set_title("Качество классификации")
axes[0].set_ylabel("Метрика")
axes[0].legend()

bars_t = axes[1].bar(names, full_comparison_df["total_embed_time_s"], color=["#1abc9c", "#f39c12", "#e74c3c"], edgecolor="black")
axes[1].set_title("Время формирования эмбеддингов")
axes[1].set_ylabel("Секунды")
axes[1].tick_params(axis="x", rotation=10)
for bar, spd in zip(bars_t, full_comparison_df["speed_texts_per_sec"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{bar.get_height():.1f}с ({spd:.0f} т/с)",
                 ha="center", va="bottom", fontsize=9)
axes[1].set_ylim(0, full_comparison_df["total_embed_time_s"].max() * 1.2)

for idx, row in full_comparison_df.iterrows():
    axes[2].scatter(row["speed_texts_per_sec"], row["f1_macro"], s=max(120, row["params_M"] * 1.5),
                    color=["#1abc9c", "#f39c12", "#e74c3c"][idx], edgecolor="black", label=row["display_name"])
    axes[2].annotate(row["display_name"], (row["speed_texts_per_sec"], row["f1_macro"]),
                     textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
axes[2].set_xscale("log")
axes[2].set_title("Скорость и F1-macro")
axes[2].set_xlabel("Текстов/сек (log)")
axes[2].set_ylabel("F1-macro")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# F1 по классам и зависимость F1 от длины текста
error_df = test_df[["text", "label", "label_name", "word_len"]].copy()
for key, res in lr_results.items():
    error_df[f"pred_{key}"] = res["y_pred"]
    error_df[f"correct_{key}"] = (res["y_pred"] == y_test)

per_class_rows = []
for key, res in lr_results.items():
    f1s = f1_score(y_test, res["y_pred"], average=None, labels=[0, 1, 2])
    per_class_rows.append({"Модель": res["display_name"], "Negative": round(f1s[0], 4), "Neutral": round(f1s[1], 4), "Positive": round(f1s[2], 4)})
per_class_df = pd.DataFrame(per_class_rows)

bins = [0, 100, 250, 400, 600, 100000]
bin_labels = ["≤100", "101–250", "251–400", "401–600", ">600"]
error_df["len_bucket"] = pd.cut(error_df["word_len"], bins=bins, labels=bin_labels)

bucket_rows = []
for b_lbl in bin_labels:
    sub = error_df[error_df["len_bucket"] == b_lbl]
    if len(sub) == 0:
        continue
    row = {"Длина": b_lbl, "N": len(sub)}
    for key, res in lr_results.items():
        row[res["display_name"]] = round(f1_score(sub["label"], sub[f"pred_{key}"], average="macro"), 4)
    bucket_rows.append(row)
bucket_df = pd.DataFrame(bucket_rows)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.barplot(data=per_class_df.melt(id_vars="Модель", var_name="Класс", value_name="F1"), x="Класс", y="F1", hue="Модель", ax=axes[0])
axes[0].set_title("F1 по каждому классу")
axes[0].set_ylim(0, 1.05)

for key, res in lr_results.items():
    axes[1].plot(bucket_df["Длина"], bucket_df[res["display_name"]], marker="o", linewidth=2, label=res["display_name"])
axes[1].set_title("Зависимость F1 от длины текста")
axes[1].set_xlabel("Слова")
axes[1].set_ylabel("F1-macro")
axes[1].legend()

plt.tight_layout()
plt.savefig(PLOTS_DIR / "07_errors_by_length.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Пример запуска на своих отзывах

# %%
sample_reviews = [
    "Отличный фильм! Прекрасная игра актеров, сильный сюжет и красивая музыка, смотрел на одном дыхании.",
    "Фильм в целом неплохой, есть хорошие сцены и интересная идея, но концовка показалась затянутой и слабой.",
    "Ужасно скучное и бессмысленное кино. Потратил два часа впустую, никому не советую.",
]

best_key = max(lr_results, key=lambda k: lr_results[k]["f1_macro"])
best_spec = embeddings_store[best_key]["spec"]
best_clf = lr_results[best_key]["clf"]

tok_demo, mod_demo = load_hf_model_manual(best_spec, DEVICE)
X_demo = manual_encode_texts(
    sample_reviews,
    tok_demo,
    mod_demo,
    best_spec["pooling"],
    best_spec["max_seq_length"],
    batch_size=8,
    token_budget=4096,
    device=DEVICE,
    prefix=best_spec["prefix"],
    desc="Demo",
)
demo_probs = best_clf.predict_proba(X_demo)
demo_preds = np.argmax(demo_probs, axis=1)

print(f"Пример предсказаний ({best_spec['display_name']}):")
for txt, pred, probs in zip(sample_reviews, demo_preds, demo_probs):
    print(f"  [{ID2LABEL[pred]} | p={probs[pred]:.3f}] {txt}")

del mod_demo, tok_demo
gc.collect()
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

# %% [markdown]
# ## 8. Итоговая сводка и автопроверка

# %%
print("=== СВОДКА РЕЗУЛЬТАТОВ ===")
print(f"Датасет: всего={len(df)}, train={len(train_df)}, test={len(test_df)}")
print(f"Баланс классов (%): {dict(zip(CLASS_NAMES, class_pct.values))}")
print(f"Gradient check error: {grad_check_err:.2e}")
print("-" * 72)

for _, row in full_comparison_df.iterrows():
    k = row["model_key"]
    lh = lr_results[k]["loss_history"]
    f1s = per_class_df.loc[per_class_df["Модель"] == row["display_name"]].iloc[0]
    print(
        f"{row['display_name']:<22} | dim={int(row['emb_dim']):<4} | "
        f"t={row['total_embed_time_s']:>6.1f}s ({row['speed_texts_per_sec']:>6.1f} т/с) | "
        f"VRAM={row['peak_vram_mb']:>6.1f}MB | "
        f"loss: {lh[0]:.3f}->{lh[-1]:.3f} | "
        f"Acc={row['accuracy']:.4f} | F1={row['f1_macro']:.4f} "
        f"(Neg={f1s['Negative']:.3f}, Neu={f1s['Neutral']:.3f}, Pos={f1s['Positive']:.3f}) | "
        f"AUC={row['roc_auc_ovr']:.4f} | Sil={row['silhouette_cos']:.4f}"
    )

print("-" * 72)
print("F1-macro по длине:")
print(bucket_df.to_string(index=False))

# Автопроверка обучения
best_row = full_comparison_df.loc[full_comparison_df["f1_macro"].idxmax()]
fastest_row = full_comparison_df.loc[full_comparison_df["speed_texts_per_sec"].idxmax()]
all_loss_ok = all(lr_results[k]["loss_history"][-1] < lr_results[k]["loss_history"][0] for k in lr_results)
neutral_min_f1 = per_class_df["Neutral"].min()

print("-" * 72)
print("ПРОВЕРКА:")
print(f"  Loss снижался у всех моделей: {'OK' if all_loss_ok else 'FAIL'}")
print(f"  Лучшее качество: {best_row['display_name']} (F1-macro={best_row['f1_macro']}, Acc={best_row['accuracy']})")
print(f"  Самая быстрая:   {fastest_row['display_name']} ({fastest_row['speed_texts_per_sec']} т/с)")
print(f"  Слабое место:    класс Neutral (min F1={neutral_min_f1:.4f} из-за дисбаланса классов)")