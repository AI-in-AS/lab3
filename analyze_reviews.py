import gc
import warnings
import numpy as np
import pandas as pd
import torch
from datasets import DatasetDict, concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ID2LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}

# 1. Загрузка датасета и формирование стратифицированной подвыборки (1500 отзывов)
# Используем подвыборку с сохранением исходных пропорций классов для быстрого анализа на CPU
ds = load_dataset("blinoff/kinopoisk", revision="refs/convert/parquet")
if isinstance(ds, DatasetDict):
    ds = concatenate_datasets([ds[s] for s in ds.keys()])
raw_df = ds.to_pandas()

LABEL_MAPPING = {"Bad": 0, "Neutral": 1, "Good": 2}
df = pd.DataFrame({
    "text": raw_df["content"].fillna("").astype(str).str.strip(),
    "label": raw_df["grade3"].map(LABEL_MAPPING),
}).dropna().drop_duplicates(subset=["text"]).reset_index(drop=True)
df["label"] = df["label"].astype(int)

df_small, _ = train_test_split(df, train_size=1500, stratify=df["label"], random_state=RANDOM_STATE)
train_df, test_df = train_test_split(df_small, test_size=0.2, stratify=df_small["label"], random_state=RANDOM_STATE)
train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)
y_train, y_test = train_df["label"].values, test_df["label"].values


# 2. Извлечение L2-нормированных текстовых эмбеддингов с помощью предобученных моделей
@torch.no_grad()
def encode_texts(texts, hf_name, arch, pooling, max_len, prefix=""):
    tok = AutoTokenizer.from_pretrained(hf_name)
    mod = T5EncoderModel.from_pretrained(hf_name) if arch == "t5" else AutoModel.from_pretrained(hf_name)
    mod.to(DEVICE).eval()

    # Добавляем задачный префикс перед текстом (требуется для E5 и FRIDA)
    prefixed = [prefix + t for t in texts] if prefix else texts
    embs = []
    for i in tqdm(range(0, len(prefixed), 16), desc=hf_name.split("/")[-1]):
        enc = tok(prefixed[i:i+16], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
        out = mod(**enc).last_hidden_state

        # Агрегация скрытых состояний токенов в единый вектор текста (CLS или Mean pooling)
        if pooling == "cls":
            vec = out[:, 0, :]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.size()).float()
            vec = torch.sum(out * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

        # L2-нормализация переводит эмбеддинги на единичную сферу для корректного сравнения по косинусу
        vec = vec / torch.norm(vec, dim=1, keepdim=True).clamp(min=1e-12)
        embs.append(vec.cpu().numpy())

    del mod, tok
    gc.collect()
    return np.vstack(embs).astype(np.float32)


# 3. Многоклассовая логистическая регрессия с L2-регуляризацией и оптимизатором Adam (NumPy)
def fit_predict_lr(X_tr, y_tr, X_te, epochs=60, lr=0.05, reg=1e-5):
    rng = np.random.default_rng(RANDOM_STATE)
    W = np.zeros((X_tr.shape[1], 3), dtype=np.float32)
    b = np.zeros((1, 3), dtype=np.float32)
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(3, dtype=np.float32)[y_tr]
    step = 0

    for ep in range(epochs):
        # Косинусное затухание скорости обучения (Cosine Annealing) от 0.05 до 0.0001
        lr_t = 1e-4 + 0.5 * (lr - 1e-4) * (1 + np.cos(np.pi * ep / (epochs - 1)))
        perm = rng.permutation(len(X_tr))

        for s in range(0, len(X_tr), 128):
            idx = perm[s:s+128]
            Xb, Yb = X_tr[idx], Y[idx]

            # Прямой проход: вычисление логитов и численно устойчивый Softmax
            z = Xb @ W + b
            p = np.exp(z - z.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)

            # Обратный проход: аналитические градиенты кросс-энтропии и L2-штрафа
            diff = (p - Yb) / len(idx)
            gW, gb = Xb.T @ diff + reg * W, diff.sum(axis=0, keepdims=True)

            # Шаг обновления весов методом Adam с коррекцией смещения моментов
            step += 1
            mW, vW = 0.9 * mW + 0.1 * gW, 0.999 * vW + 0.001 * (gW ** 2)
            mb, vb = 0.9 * mb + 0.1 * gb, 0.999 * vb + 0.001 * (gb ** 2)
            W -= lr_t * (mW / (1 - 0.9 ** step)) / (np.sqrt(vW / (1 - 0.999 ** step)) + 1e-8)
            b -= lr_t * (mb / (1 - 0.9 ** step)) / (np.sqrt(vb / (1 - 0.999 ** step)) + 1e-8)

    # Расчёт итоговых вероятностей классов на тестовой выборке
    z_te = X_te @ W + b
    probs = np.exp(z_te - z_te.max(axis=1, keepdims=True))
    return probs / probs.sum(axis=1, keepdims=True)


# 4. Получение эмбеддингов, расчёт центроидов классов и обучение классификатора для всех 3 моделей
MODELS = [
    ("rubert", "RuBERT-tiny2", "cointegrated/rubert-tiny2", "bert", "cls", 2048, ""),
    ("e5", "Multilingual E5-small", "intfloat/multilingual-e5-small", "bert", "mean", 512, "query: "),
    ("frida", "FRIDA", "ai-forever/FRIDA", "t5", "cls", 512, "categorize_sentiment: "),
]

results = {}
for key, name, hf_name, arch, pool, mlen, pref in MODELS:
    X_tr = encode_texts(train_df["text"].tolist(), hf_name, arch, pool, mlen, pref)
    X_te = encode_texts(test_df["text"].tolist(), hf_name, arch, pool, mlen, pref)

    # Центроиды — усреднённые нормированные векторы каждого класса в пространстве эмбеддингов
    centroids = np.vstack([
        X_tr[y_train == c].mean(axis=0) / np.linalg.norm(X_tr[y_train == c].mean(axis=0))
        for c in range(3)
    ])
    probs = fit_predict_lr(X_tr, y_train, X_te)
    results[key] = {
        "name": name,
        "X_te": X_te,
        "centroids": centroids,
        "probs": probs,
        "preds": np.argmax(probs, axis=1),
    }


# 5. Отбор по 2 показательных текста каждого класса (Negative, Neutral, Positive)
# Первый пример — уверенное распознавание лучшей моделью; второй — сложный/пограничный отзыв
sample_indices = []
for cls_id in range(3):
    cls_idx = np.where(y_test == cls_id)[0]
    frida_ok = results["frida"]["preds"][cls_idx] == cls_id
    rubert_bad = results["rubert"]["preds"][cls_idx] != cls_id

    idx1 = cls_idx[frida_ok][0] if np.any(frida_ok) else cls_idx[0]
    idx2 = cls_idx[frida_ok & rubert_bad][0] if np.any(frida_ok & rubert_bad) else cls_idx[1]
    sample_indices.extend([idx1, idx2])


# 6. Вывод сравнительного анализа текстов: косинусное сходство с центроидами и вероятности моделей
for n, idx in enumerate(sample_indices, 1):
    true_lbl = y_test[idx]
    txt = test_df.loc[idx, "text"].replace("\n", " ")[:400]
    print(f"\n{'=' * 80}")
    print(f"ПРИМЕР {n} | Истинный класс: {ID2LABEL[true_lbl]} | Слов: {len(test_df.loc[idx, 'text'].split())}")
    print(f"Текст: «{txt}...»\n")

    for res in results.values():
        cos = res["X_te"][idx] @ res["centroids"].T
        p = res["probs"][idx]
        mark = "ВЕРНО" if res["preds"][idx] == true_lbl else "ОШИБКА"
        print(
            f"  {res['name']:<22} -> {ID2LABEL[res['preds'][idx]]:<8} [{mark:<6}] | "
            f"Центроиды (Neg/Neu/Pos): {cos[0]:.3f}/{cos[1]:.3f}/{cos[2]:.3f} | "
            f"Вероятности: {p[0]:.2f}/{p[1]:.2f}/{p[2]:.2f}"
        )
