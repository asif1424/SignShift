# %% [markdown]
# # SignShift: detecting and removing sign-reversing directions in pretrained representations
#
# **Question.** Do frozen pretrained representations contain directions whose relationship with
# the label reverses sign across environments, and does removing them improve worst-group and
# out-of-distribution accuracy?
#
# All methods are linear classifiers trained on the same frozen embeddings, so the comparison
# isolates the effect of the last-layer method.
#
# | Section | Content |
# |---|---|
# | 0 | Configuration |
# | 1 | Embedding extraction (frozen backbones, cached to Google Drive) |
# | 2 | Features, linear classifier, metrics |
# | 3 | Groups and environments |
# | 4 | Sign-reversal scores (the SignShift method) |
# | 5 | Baselines and SignShift variants |
# | 6 | Experiment protocol |
# | 7 | Implementation check on synthetic data |
# | 8 | Experiments on real data |
# | 9 | Results: main table, paired tests, Figure 1, diagnosis, ablations |
#
# **Running in Colab:** select a GPU runtime, set `DATASETS` in Section 0, then run all cells.
# Embeddings and results are stored in Google Drive; completed runs are loaded, not repeated.

# %% [markdown]
# ## 0. Configuration

# %%
import glob
import json
import os
import subprocess
import sys
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

try:
    get_ipython()  # noqa: F821
except NameError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_COLAB = "google.colab" in sys.modules
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Real datasets to run (the synthetic check in Section 7 always runs first).
# Options: waterbirds, celeba, civilcomments, multinli, camelyon17, acs_income, fmow
DATASETS = ["waterbirds"]
BACKBONES = {"image": ["clip", "resnet50"], "text": ["bert"], "tabular": ["raw"], "synthetic": ["raw"]}

CFG = dict(
    VERSION="v3",                 # tag of the results files; changing it forces new runs
    SEEDS=[0, 1, 2, 3, 4],        # each seed refits every method on a random 90% of the training set
    TRAIN_FRAC=0.9,
    PCA_DIMS=256,                 # standardised embeddings are rotated onto this many PCA directions
    L2_GRID=[1e-4, 1e-3, 1e-2, 1e-1],
    # SignShift
    REVERSAL_TAU=0.5,             # stability below this ...
    REVERSAL_T=3.0,               # ... and |t| >= this with opposite signs in two environments
    ROUNDS_GRID=[1, 2, 4, 8],     # rounds of detection and removal
    LAMBDA_GRID=[1.0, 10.0, 100.0],   # penalty variant
    TAU_GRID=[0.3, 0.5, 0.7],     # per-coordinate ablation
    UNSTABLE_TAU=0.5,             # threshold for counting unstable coordinates (Figure 1)
    MIN_PER_CLASS=5,
    # baselines
    DRO_ETA_GRID=[0.01, 0.1],
    IRM_BETA_GRID=[1.0, 10.0, 100.0],
    JTT_UP_GRID=[5.0, 20.0, 50.0],
    ISR_K_GRID=[1, 2, 4],
    DFR_SUBSAMPLES=10,
    # evaluation
    BOOTSTRAP=2000,               # resamples for the paired tests
    # extraction
    MAX_PER_SPLIT={"celeba": None, "civilcomments": 100_000, "multinli": 100_000,
                   "camelyon17": 50_000, "fmow": 50_000, "acs_income": 20_000},
    BATCH=256,
)

USE_DRIVE = IN_COLAB
ROOT = "/content/drive/MyDrive/SignShift" if USE_DRIVE else "signshift_work"
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
DATA_DIR = "/content/data" if IN_COLAB else os.path.join(ROOT, "data")
EMB_DIR, RES_DIR, FIG_DIR = (os.path.join(ROOT, d) for d in ("embeddings", "results", "figures"))
for _d in (DATA_DIR, EMB_DIR, RES_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


def pip_install(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


print(f"device: {DEV} | torch {torch.__version__} | storage: {ROOT}")

# %% [markdown]
# ## 1. Embedding extraction
#
# Each example passes once through a frozen backbone. Embeddings, labels, split and metadata are
# saved to `embeddings/<dataset>__<backbone>.npz`; an existing file is reused.
#
# | Dataset | Source | Label | Attribute / environment | Evaluation |
# |---|---|---|---|---|
# | waterbirds | WILDS | bird type | background | worst (background × label) group |
# | celeba | WILDS | blond hair | male | worst (male × label) group |
# | civilcomments | WILDS | toxic | identity mentioned | worst (identity × label) group, 8 identities |
# | multinli | Hugging Face | 3 NLI classes | negation word in hypothesis | worst (negation × label) group |
# | camelyon17 | WILDS | tumour | hospital | accuracy on the held-out test hospital |
# | fmow | WILDS (~50 GB) | 62 land-use classes | region | worst region on the test years |
# | acs_income | folktables | income > $50k | US state | worst held-out test state |

# %%
SPECS = {
    "synthetic":     dict(modality="synthetic", attr="attr", env_mode="aligned", eval="attr_y"),
    "waterbirds":    dict(modality="image", wilds="waterbirds", attr="background", env_mode="aligned",
                          eval="attr_y", splits={"train": "train", "val": "val", "test": "test"}),
    "celeba":        dict(modality="image", wilds="celebA", attr="male", env_mode="aligned",
                          eval="attr_y", splits={"train": "train", "val": "val", "test": "test"}),
    "camelyon17":    dict(modality="image", wilds="camelyon17", attr="hospital", env_mode="field", eval="attr",
                          splits={"train": "train", "id_val": "id_val", "val": "val", "test": "test"}),
    "fmow":          dict(modality="image", wilds="fmow", attr="region", env_mode="field", eval="attr",
                          splits={"train": "train", "id_val": "id_val", "val": "val", "test": "test"}),
    "civilcomments": dict(modality="text", wilds="civilcomments", attr="identity_any", env_mode="aligned",
                          eval="civil", splits={"train": "train", "val": "val", "test": "test"}),
    "multinli":      dict(modality="text", attr="negation", env_mode="aligned", eval="attr_y"),
    "acs_income":    dict(modality="tabular", attr="state", env_mode="field", eval="attr"),
}
CIVIL_IDENTITIES = ["male", "female", "lgbtq", "christian", "muslim", "other_religions", "black", "white"]
NEGATION_WORDS = {"no", "never", "nobody", "nothing"}
ACS_TRAIN_STATES = ["CA", "TX", "NY", "FL", "IL"]
ACS_TEST_STATES = ["PA", "OH", "GA", "NC", "MI", "WA", "AZ", "MA"]
CLIP_MEAN, CLIP_STD = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def emb_path(dataset, backbone):
    return os.path.join(EMB_DIR, f"{dataset}__{backbone}.npz")


def save_embeddings(dataset, backbone, Z, y, split, meta, fields):
    np.savez_compressed(emb_path(dataset, backbone), Z=Z.astype(np.float16), y=y.astype(np.int64),
                        split=np.array(split), meta=meta.astype(np.int64), fields=np.array(fields))


def sample_indices(idx, cap, seed=0):
    """Fixed random subset of at most `cap` indices (for the largest datasets)."""
    if cap is None or len(idx) <= cap:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, cap, replace=False))


def load_image_backbone(name):
    """Frozen image encoder and its preprocessing."""
    import torchvision
    from torchvision import transforms as T
    if name == "clip":
        from transformers import CLIPModel
        clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(DEV)

        def encode(x):
            # Image embedding = projection of the pooled vision output (version-independent).
            return clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output)

        tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
        return encode, tf
    if name == "resnet50":
        model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        model.fc = torch.nn.Identity()
    elif name == "vit":
        model = torchvision.models.vit_b_16(weights="IMAGENET1K_V1")
        model.heads = torch.nn.Identity()
    else:
        raise ValueError(name)
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])
    return model.eval().to(DEV), tf


@torch.no_grad()
def extract_wilds_image(dataset, backbone):
    pip_install("wilds")
    from torch.utils.data import DataLoader
    from wilds import get_dataset
    from wilds.datasets.wilds_dataset import WILDSSubset
    spec = SPECS[dataset]
    ds = get_dataset(dataset=spec["wilds"], download=True, root_dir=DATA_DIR)
    encode, tf = load_image_backbone(backbone)
    Zs, ys, metas, splits = [], [], [], []
    for role, name in spec["splits"].items():
        if name not in ds.split_dict:
            continue
        idx = sample_indices(np.where(ds.split_array == ds.split_dict[name])[0],
                             CFG["MAX_PER_SPLIT"].get(dataset))
        loader = DataLoader(WILDSSubset(ds, idx, tf), batch_size=CFG["BATCH"], num_workers=2)
        for x, y, m in loader:
            with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
                z = encode(x.to(DEV))
            Zs.append(z.float().cpu().numpy()); ys.append(y.numpy()); metas.append(m.numpy())
            splits += [role] * len(y)
    fields = [f.lower() for f in ds.metadata_fields]
    save_embeddings(dataset, backbone, np.concatenate(Zs), np.concatenate(ys), splits,
                    np.concatenate(metas), fields)


def load_text_backbone(name):
    from transformers import AutoModel, AutoTokenizer
    assert name == "bert", name
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    return tok, AutoModel.from_pretrained("bert-base-uncased").eval().to(DEV)


@torch.no_grad()
def encode_texts(tok, model, first, second=None, max_len=128):
    """Mean-pooled BERT embeddings (weighted by the attention mask)."""
    out = []
    for i in range(0, len(first), CFG["BATCH"]):
        a = list(first[i:i + CFG["BATCH"]])
        b = None if second is None else list(second[i:i + CFG["BATCH"]])
        enc = tok(a, b, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
        with torch.autocast(device_type="cuda", enabled=DEV == "cuda"):
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h.float() * mask).sum(1) / mask.sum(1)).cpu().numpy())
    return np.concatenate(out)


def extract_civilcomments(backbone):
    pip_install("wilds")
    from wilds import get_dataset
    ds = get_dataset(dataset="civilcomments", download=True, root_dir=DATA_DIR)
    tok, model = load_text_backbone(backbone)
    texts = np.array(ds._text_array, dtype=object)
    meta, y = ds.metadata_array.numpy(), ds.y_array.numpy()
    Zs, ys, metas, splits = [], [], [], []
    for role, name in SPECS["civilcomments"]["splits"].items():
        idx = sample_indices(np.where(ds.split_array == ds.split_dict[name])[0],
                             CFG["MAX_PER_SPLIT"]["civilcomments"])
        Zs.append(encode_texts(tok, model, texts[idx])); ys.append(y[idx]); metas.append(meta[idx])
        splits += [role] * len(idx)
    save_embeddings("civilcomments", backbone, np.concatenate(Zs), np.concatenate(ys), splits,
                    np.concatenate(metas), [f.lower() for f in ds.metadata_fields])


def extract_multinli(backbone):
    """Train: MNLI train (subsampled); validation: matched; test: mismatched.
    Attribute: a negation word in the hypothesis (the spurious cue studied by Gururangan et al.)."""
    from datasets import load_dataset
    mnli = load_dataset("nyu-mll/multi_nli")
    tok, model = load_text_backbone(backbone)
    parts = {"train": mnli["train"], "val": mnli["validation_matched"], "test": mnli["validation_mismatched"]}
    Zs, ys, metas, splits = [], [], [], []
    for role, d in parts.items():
        d = d.filter(lambda ex: ex["label"] in (0, 1, 2))
        d = d.select(sample_indices(np.arange(len(d)),
                                    CFG["MAX_PER_SPLIT"]["multinli"] if role == "train" else None))
        neg = np.array([any(w.strip(".,!?\"'") in NEGATION_WORDS for w in h.lower().split())
                        for h in d["hypothesis"]], dtype=np.int64)
        lab = np.array(d["label"], dtype=np.int64)
        Zs.append(encode_texts(tok, model, d["premise"], d["hypothesis"]))
        ys.append(lab); metas.append(np.stack([neg, lab], 1)); splits += [role] * len(lab)
    save_embeddings("multinli", backbone, np.concatenate(Zs), np.concatenate(ys), splits,
                    np.concatenate(metas), ["negation", "y"])


def extract_acs_income(backbone="raw"):
    """ACS Income (folktables, 2018 1-year). Training states are split 80/20 into train and
    validation; held-out states form the out-of-distribution test set. Features: numeric
    columns plus one-hot categorical columns."""
    pip_install("folktables")
    import pandas as pd
    from folktables import ACSDataSource, ACSIncome
    src = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person",
                        root_dir=os.path.join(DATA_DIR, "folktables"))
    frames, cap = [], CFG["MAX_PER_SPLIT"]["acs_income"]
    for s_i, st in enumerate(ACS_TRAIN_STATES + ACS_TEST_STATES):
        X, y, _ = ACSIncome.df_to_pandas(src.get_data(states=[st], download=True))
        X = X.assign(_y=y.values.ravel().astype(int), _state=s_i)
        frames.append(X.sample(n=min(cap, len(X)), random_state=0))
    df = pd.concat(frames, ignore_index=True)
    cat = [c for c in ["COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"] if c in df]
    feats = pd.get_dummies(df.drop(columns=["_y", "_state"]), columns=cat, dtype=np.float32)
    rng = np.random.default_rng(0)
    in_train_state = df["_state"].values < len(ACS_TRAIN_STATES)
    split = np.where(~in_train_state, "test", np.where(rng.random(len(df)) < 0.8, "train", "val"))
    save_embeddings("acs_income", backbone, feats.values, df["_y"].values, split,
                    np.stack([df["_state"].values, df["_y"].values], 1), ["state", "y"])


def make_synthetic(n_train=6000, n_eval=2000, d=64, seed=0):
    """Embeddings with known structure: 5 predictive directions (same sign everywhere) and
    3 spurious directions. The attribute agrees with the label for 95% of training samples and
    for 50% of validation and test samples, as in Waterbirds."""
    rng = np.random.default_rng(seed)

    def draw(n, p_agree):
        y = rng.integers(0, 2, n)
        a = np.where(rng.random(n) < p_agree, y, 1 - y)
        Z = rng.normal(0, 1, (n, d))
        Z[:, :5] += 0.6 * (2 * y[:, None] - 1)
        Z[:, 5:8] += 2.0 * (2 * a[:, None] - 1)
        return Z, y, a

    parts = [draw(n_train, 0.95), draw(n_eval, 0.5), draw(n_eval, 0.5)]
    Z, y, a = (np.concatenate([p[i] for p in parts]) for i in range(3))
    split = ["train"] * n_train + ["val"] * n_eval + ["test"] * n_eval
    save_embeddings("synthetic", "raw", Z, y, split, np.stack([a, y], 1), ["attr", "y"])


def ensure_embeddings(dataset, backbone):
    if os.path.exists(emb_path(dataset, backbone)):
        return
    t0 = time.time()
    if dataset == "synthetic":
        make_synthetic()
    elif dataset == "civilcomments":
        extract_civilcomments(backbone)
    elif dataset == "multinli":
        extract_multinli(backbone)
    elif dataset == "acs_income":
        extract_acs_income(backbone)
    else:
        extract_wilds_image(dataset, backbone)
    if dataset != "synthetic":
        print(f"[{dataset}/{backbone}] embeddings extracted ({(time.time() - t0) / 60:.1f} min)")

# %% [markdown]
# ## 2. Features, linear classifier, metrics
#
# * **Features.** Embeddings are standardised with training statistics and rotated onto the top
#   `PCA_DIMS` principal directions of the training set. The rotation keeps the geometry of the
#   standardised features (no per-direction whitening, which would mix spurious and predictive
#   directions); one global scale sets the average variance to 1.
# * **Classifier.** Full-batch softmax regression with L-BFGS, optional sample weights, and a
#   per-direction ridge penalty implemented by rescaling the features.
# * **Metrics.** Worst-group accuracy; the average accuracy; and, for (attribute × label) group
#   datasets, the average weighted by training group proportions (the convention for Waterbirds).

# %%
def standardize_pca(Z, train, dims, seed=0):
    Z = Z.astype(np.float32)
    X = (Z - Z[train].mean(0)) / (Z[train].std(0) + 1e-6)
    Xt = X[train]
    if len(Xt) > 50_000:
        Xt = Xt[np.random.default_rng(seed).choice(len(Xt), 50_000, replace=False)]
    center = Xt.mean(0)
    _, _, Vt = np.linalg.svd(Xt - center, full_matrices=False)
    P = (X - center) @ Vt[:min(dims, Vt.shape[0])].T
    return (P / (np.sqrt((P[train] ** 2).mean()) + 1e-6)).astype(np.float32)


class Linear:
    """Softmax-regression weights W (D x K) and bias b (K)."""

    def __init__(self, W, b):
        self.W, self.b = W, b

    def predict(self, X):
        return (X @ self.W + self.b).argmax(1)


def fit_linear(X, y, K, l2, weight=None, scale=None, max_iter=100):
    """Minimise  mean_i w_i CE_i + (l2/2) sum_j ||W_j||^2 / scale_j^2.
    `scale` multiplies the features, which is equivalent to a per-direction penalty."""
    Xt = torch.as_tensor(X, device=DEV)
    if scale is not None:
        Xt = Xt * torch.as_tensor(scale, device=DEV, dtype=torch.float32)
    yt = torch.as_tensor(y, device=DEV)
    wt = None if weight is None else torch.as_tensor(weight / weight.mean(), device=DEV, dtype=torch.float32)
    W = torch.zeros(Xt.shape[1], K, device=DEV, requires_grad=True)
    b = torch.zeros(K, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        ce = F.cross_entropy(Xt @ W + b, yt, reduction="none")
        loss = (ce if wt is None else ce * wt).mean() + 0.5 * l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    Wn = W.detach().cpu().numpy()
    if scale is not None:
        Wn = Wn * scale[:, None]
    return Linear(Wn, b.detach().cpu().numpy())


def metrics(model, X, y, groups, weights=None):
    """avg, worst-group and per-group accuracy; avg_w uses `weights` (group name -> weight)."""
    correct = model.predict(X) == y
    accs = {name: float(correct[m].mean()) for name, m in groups if m.sum() > 0}
    out = dict(avg=float(correct.mean()), worst=min(accs.values()) if accs else float(correct.mean()),
               groups=accs)
    if weights:
        tot = sum(weights[g] for g in accs if g in weights)
        out["avg_w"] = sum(weights[g] * accs[g] for g in accs if g in weights) / tot if tot else out["avg"]
    else:
        out["avg_w"] = out["avg"]
    return out


def direction_weights(model):
    """Weight of each direction: binary -> w1 - w0; multi-class -> class-centred weights."""
    W = model.W
    return (W[:, 1] - W[:, 0])[:, None] if W.shape[1] == 2 else W - W.mean(1, keepdims=True)

# %% [markdown]
# ## 3. Groups and environments
#
# * **Groups** (disjoint) are used by GroupDRO and DFR; **evaluation groups** may overlap
#   (CivilComments: each identity × label).
# * **Environments** are the units across which SignShift compares label effects:
#   * `aligned` (Waterbirds, CelebA, CivilComments, MultiNLI): for each class, samples with that
#     class's most frequent training attribute form the *aligned* environment; all others form
#     the *conflicting* environment.
#   * `field` (Camelyon17, FMoW, ACS Income): the natural environment (hospital, region, state).
#   * `inferred` (no group labels): ERM-correct vs ERM-incorrect training samples, by 2-fold
#     cross-fitting.

# %%
def load_dataset(dataset, backbone):
    f = np.load(emb_path(dataset, backbone), allow_pickle=True)
    fields = [str(x) for x in f["fields"]]
    d = dict(name=dataset, backbone=backbone, y=f["y"], split=f["split"].astype(str), meta=f["meta"],
             fields=fields, spec=SPECS[dataset])
    d["X"] = standardize_pca(f["Z"], d["split"] == "train", CFG["PCA_DIMS"])
    d["K"] = int(d["y"].max()) + 1
    d["attr"] = d["meta"][:, fields.index(d["spec"]["attr"])]
    d["gid"] = d["attr"] * d["K"] + d["y"] if d["spec"]["env_mode"] == "aligned" else d["attr"].copy()
    return d


def eval_groups(d, mask):
    """Evaluation groups within `mask`: list of (name, boolean mask)."""
    y, a, kind = d["y"], d["attr"], d["spec"]["eval"]
    if kind == "attr_y":
        return [(f"a{ai}_y{yi}", mask & (a == ai) & (y == yi))
                for ai in np.unique(a[mask]) for yi in np.unique(y[mask])]
    if kind == "attr":
        return [(f"a{ai}", mask & (a == ai)) for ai in np.unique(a[mask])]
    if kind == "civil":
        out = []
        for ident in CIVIL_IDENTITIES:
            if ident in d["fields"]:
                col = d["meta"][:, d["fields"].index(ident)] > 0
                out += [(f"{ident}_y{yi}", mask & col & (y == yi)) for yi in (0, 1)]
        return out
    raise ValueError(kind)


def train_group_weights(d, train):
    """Training proportions of the (attribute × label) groups (weighted average accuracy)."""
    if d["spec"]["eval"] != "attr_y":
        return None
    return {name: float(m.sum() / train.sum()) for name, m in eval_groups(d, train)}


def make_envs(d, train, mode=None, seed=0):
    """Environment id of every training sample (-1 elsewhere)."""
    mode = mode or d["spec"]["env_mode"]
    env = -np.ones(len(d["y"]), dtype=np.int64)
    y, a = d["y"], d["attr"]
    if mode == "aligned":
        aligned = np.zeros(len(y), dtype=bool)
        for c in np.unique(y[train]):
            vals, counts = np.unique(a[train & (y == c)], return_counts=True)
            aligned |= (y == c) & (a == vals[counts.argmax()])
        env[train] = np.where(aligned[train], 0, 1)
    elif mode == "field":
        env[train] = np.searchsorted(np.unique(a[train]), a[train])
    elif mode == "inferred":
        idx = np.where(train)[0]
        fold = np.random.default_rng(seed).integers(0, 2, len(idx))
        wrong = np.zeros(len(idx), dtype=bool)
        for k in (0, 1):
            m = fit_linear(d["X"][idx[fold != k]], y[idx[fold != k]], d["K"], 1e-2)
            wrong[fold == k] = m.predict(d["X"][idx[fold == k]]) != y[idx[fold == k]]
        env[idx] = wrong.astype(np.int64)
    else:
        raise ValueError(mode)
    return env

# %% [markdown]
# ## 4. Sign-reversal scores (the SignShift method)
#
# The idea transfers the finding of the EBRR paper (gene effects that reverse sign across
# studies) to embedding space.
#
# 1. **Label effect per environment.** Along a direction, the standardised difference of class
#    means (class *c* vs the rest) and its t-statistic. The effect vector of environment *e* is
#    δ_e = mean(x | y = c, e) − mean(x | y ≠ c, e).
# 2. **Stability** of a direction: s = |Σ_e d_e| / Σ_e |d_e|, summed over classes for more than two
#    classes. s = 1 when the effect has the same sign in every environment, s = 0 when the signs cancel.
# 3. **Candidate directions.** A spurious feature enters the δ_e with opposite signs across
#    environments; a predictive feature enters with the same sign. Candidates are the top singular
#    vectors of the centred δ_e. A candidate is **sign-reversing** if s < `REVERSAL_TAU` and its
#    effect is significant (|t| ≥ `REVERSAL_T`) with opposite signs in two environments.
# 4. **Removal.** Sign-reversing directions are projected out and the effects recomputed; with three
#    or more environments, further directions may appear, so this is repeated for several rounds.
#    With two environments at most one direction per class can be found.
# 5. **Per-coordinate scores** (each PCA direction separately) are reported for Figure 1 and as an
#    ablation; they depend on the basis, because PCA mixes spurious and predictive features that
#    are correlated in training.
#
# *Relation to ISR-Mean (Wang et al., 2022):* ISR removes every direction along which class-
# conditional means change across environments; SignShift removes only directions along which the
# label effect reverses sign. With two environments and a single spurious attribute, the two
# typically remove nearly the same direction.

# %%
def label_effects(Xu, y, env, K):
    """Effects d (E, r, classes) and t-statistics along the columns of Xu, per environment."""
    effs, ts = [], []
    classes = [1] if K == 2 else list(range(K))
    for e in np.unique(env[env >= 0]):
        m = env == e
        de, te = [], []
        for c in classes:
            pos, neg = Xu[m & (y == c)], Xu[m & (y != c)]
            if len(pos) < CFG["MIN_PER_CLASS"] or len(neg) < CFG["MIN_PER_CLASS"]:
                de.append(np.zeros(Xu.shape[1])); te.append(np.zeros(Xu.shape[1]))
                continue
            diff = pos.mean(0) - neg.mean(0)
            de.append(diff / (np.sqrt(0.5 * (pos.var(0) + neg.var(0))) + 1e-8))
            te.append(diff / (np.sqrt(pos.var(0) / len(pos) + neg.var(0) / len(neg)) + 1e-8))
        effs.append(np.stack(de, 1)); ts.append(np.stack(te, 1))
    return np.stack(effs), np.stack(ts)


def score_directions(Xu, y, env, K):
    """Stability score and sign-reversal flag of each column of Xu."""
    eff, t = label_effects(Xu, y, env, K)
    s = np.abs(eff.sum(0)).sum(1) / (np.abs(eff).sum(0).sum(1) + 1e-12)
    sig_pos = (t >= CFG["REVERSAL_T"]).any(0).any(1)
    sig_neg = (t <= -CFG["REVERSAL_T"]).any(0).any(1)
    return s, (s < CFG["REVERSAL_TAU"]) & sig_pos & sig_neg


def valid_envs(y, env):
    """Environments containing at least two classes with MIN_PER_CLASS samples."""
    out = []
    for e in np.unique(env[env >= 0]):
        _, counts = np.unique(y[env == e], return_counts=True)
        if (counts >= CFG["MIN_PER_CLASS"]).sum() >= 2:
            out.append(int(e))
    return out


def coordinate_scores(X, y, env, K):
    envs = valid_envs(y, env)
    if len(envs) < 2:
        return None, None
    return score_directions(X, y, np.where(np.isin(env, envs), env, -1), K)


def reversal_directions(X, y, env, K):
    """Candidate directions Q (D x r, orthonormal), their stability s and sign-reversal flags."""
    envs = valid_envs(y, env)
    if len(envs) < 2:
        return None, None, None
    env = np.where(np.isin(env, envs), env, -1)
    cands = []
    for c in ([1] if K == 2 else range(K)):
        deltas = [X[(env == e) & (y == c)].mean(0) - X[(env == e) & (y != c)].mean(0) for e in envs
                  if ((env == e) & (y == c)).sum() >= CFG["MIN_PER_CLASS"]
                  and ((env == e) & (y != c)).sum() >= CFG["MIN_PER_CLASS"]]
        if len(deltas) < 2:
            continue
        M = np.stack(deltas)
        _, S, Vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
        k = len(deltas) - 1
        cands.append(Vt[:k][S[:k] > 1e-8])
    if not cands:
        return None, None, None
    Q, _ = np.linalg.qr(np.concatenate(cands).T)
    s, rev = score_directions(X @ Q, y, env, K)
    return Q, s, rev


def signshift_projection(X, y, env, K, rounds):
    """Up to `rounds` rounds of detection and removal. Returns the projection P (D x D) and the
    removed orthonormal directions R (D x r)."""
    D = X.shape[1]
    P, removed = np.eye(D, dtype=np.float32), []
    for _ in range(rounds):
        Q, _, rev = reversal_directions(X @ P, y, env, K)
        if Q is None or rev.sum() == 0:
            break
        R, _ = np.linalg.qr(P @ Q[:, rev])
        P = (P - R @ R.T).astype(np.float32)
        removed.append(R)
    return P, (np.concatenate(removed, 1) if removed else np.zeros((D, 0), dtype=np.float32))


def subspace_reliance(model, R):
    """Share of a classifier's squared weight inside the subspace spanned by R."""
    w = direction_weights(model)
    return float(np.linalg.norm(R.T @ w) ** 2 / (np.linalg.norm(w) ** 2 + 1e-12)) if R.shape[1] else 0.0


def coordinate_reliance(model, s):
    """Share of a classifier's squared weight on coordinates with stability below UNSTABLE_TAU."""
    w2 = (direction_weights(model) ** 2).sum(1)
    return float(w2[s < CFG["UNSTABLE_TAU"]].sum() / (w2.sum() + 1e-12))

# %% [markdown]
# ## 5. Baselines and SignShift variants
#
# Every method is a linear classifier on the same features. Hyperparameters are selected by
# validation worst-group accuracy (the standard protocol for these benchmarks); methods that train
# on the validation set (DFR and SignShift+DFR) select on a held-out half of it. The no-group-label
# variants select by validation average accuracy.
#
# | Method | Data used for training | Description |
# |---|---|---|
# | ERM | train | ridge-regularised softmax regression |
# | GroupDRO | train, groups | online minimisation of the worst group loss (Sagawa et al., 2020) |
# | JTT | train | retrain with the errors of a first model upweighted (Liu et al., 2021) |
# | IRM | train, environments | IRMv1 penalty (Arjovsky et al., 2019) |
# | ISR-Mean | train, environments | remove the subspace of environment variation of class means (Wang et al., 2022) |
# | DFR | validation, groups | group-balanced retraining on validation data (Kirichenko et al., 2023) |
# | SignShift-proj | train, environments | remove sign-reversing directions, retrain |
# | SignShift-pen | train, environments | penalise each candidate direction by λ(1 − s) |
# | SignShift+DFR | train environments, then validation | DFR on the SignShift-projected features |
# | SignShift-coord | train, environments | ablation: per-coordinate scores |
# | ERM / SignShift (no GL) | train | no group labels anywhere (inferred environments) |

# %%
def select(candidates, score_fn):
    """Best (hyperparameters, model) pair by score_fn(model)."""
    return max(candidates, key=lambda c: score_fn(c[1]))


def method_erm(d, tr):
    return [({"l2": l2}, fit_linear(d["X"][tr], d["y"][tr], d["K"], l2)) for l2 in CFG["L2_GRID"]]


def train_adam(X, y, K, l2, loss_fn, steps=500, lr=0.01, init=None, seed=0):
    """Full-batch Adam for losses that L-BFGS does not handle (GroupDRO, IRM)."""
    torch.manual_seed(seed)
    Xt, yt = torch.as_tensor(X, device=DEV), torch.as_tensor(y, device=DEV)
    W = torch.zeros(X.shape[1], K, device=DEV) if init is None else torch.as_tensor(init.W, device=DEV).clone()
    b = torch.zeros(K, device=DEV) if init is None else torch.as_tensor(init.b, device=DEV).clone()
    W.requires_grad_(True)
    b.requires_grad_(True)
    opt = torch.optim.Adam([W, b], lr=lr)
    state = {}
    for t in range(steps):
        loss = loss_fn(Xt @ W + b, yt, t, state) + 0.5 * l2 * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return Linear(W.detach().cpu().numpy(), b.detach().cpu().numpy())


def method_groupdro(d, tr, seed):
    g_vals, g = np.unique(d["gid"][tr], return_inverse=True)
    gt, G = torch.as_tensor(g, device=DEV), len(g_vals)
    counts = torch.bincount(gt, minlength=G).float()
    out = []
    for eta in CFG["DRO_ETA_GRID"]:
        for l2 in CFG["L2_GRID"]:
            def loss_fn(logits, yt, t, state, eta=eta):
                ce = F.cross_entropy(logits, yt, reduction="none")
                gl = torch.zeros(G, device=DEV).scatter_add_(0, gt, ce) / counts
                q = state.get("q", torch.ones(G, device=DEV) / G) * torch.exp(eta * gl.detach())
                state["q"] = q / q.sum()
                return (state["q"] * gl).sum()
            out.append(({"eta": eta, "l2": l2},
                        train_adam(d["X"][tr], d["y"][tr], d["K"], l2, loss_fn, seed=seed)))
    return out


def method_jtt(d, tr):
    X, y = d["X"][tr], d["y"][tr]
    wrong = fit_linear(X, y, d["K"], 1.0).predict(X) != y
    return [({"up": up, "l2": l2}, fit_linear(X, y, d["K"], l2, weight=1.0 + (up - 1.0) * wrong))
            for up in CFG["JTT_UP_GRID"] for l2 in CFG["L2_GRID"]]


def method_irm(d, tr, env, seed, init):
    e = env[tr]
    envs = [torch.as_tensor(np.where(e == k)[0], device=DEV) for k in np.unique(e)]
    out = []
    for beta in CFG["IRM_BETA_GRID"]:
        for l2 in CFG["L2_GRID"]:
            def loss_fn(logits, yt, t, state, beta=beta):
                scale = torch.tensor(1.0, device=DEV, requires_grad=True)
                risks, pens = [], []
                for idx in envs:
                    r = F.cross_entropy(logits[idx] * scale, yt[idx])
                    g = torch.autograd.grad(r, [scale], create_graph=True)[0]
                    risks.append(r)
                    pens.append(g ** 2)
                b = beta if t >= 100 else 1.0          # penalty warm-up, as in Arjovsky et al.
                return (torch.stack(risks).mean() + b * torch.stack(pens).mean()) / max(1.0, b)
            out.append(({"beta": beta, "l2": l2},
                        train_adam(d["X"][tr], d["y"][tr], d["K"], l2, loss_fn, init=init, seed=seed)))
    return out


def isr_mean_basis(X, y, env, K, k):
    """ISR-Mean: per class, the top principal directions of the environment means."""
    dirs = []
    for c in range(K):
        means = [X[(env == e) & (y == c)].mean(0) for e in np.unique(env[env >= 0])
                 if ((env == e) & (y == c)).sum() >= CFG["MIN_PER_CLASS"]]
        if len(means) < 2:
            continue
        M = np.stack(means)
        _, _, Vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
        dirs.append(Vt[:min(k, len(means) - 1)])
    if not dirs:
        return None
    return np.linalg.qr(np.concatenate(dirs).T)[0]


def method_isr(d, tr, env):
    out = []
    for k in CFG["ISR_K_GRID"]:
        Q = isr_mean_basis(d["X"][tr], d["y"][tr], env[tr], d["K"], k)
        if Q is None:
            continue
        P = np.eye(d["X"].shape[1], dtype=np.float32) - Q @ Q.T
        for l2 in CFG["L2_GRID"]:
            m = fit_linear(d["X"][tr] @ P, d["y"][tr], d["K"], l2)
            out.append(({"k": k, "removed": int(Q.shape[1]), "l2": l2}, Linear(P @ m.W, m.b)))
    return out


def signshift_projections(d, tr, env):
    """Distinct SignShift projections over ROUNDS_GRID."""
    out = []
    for rounds in CFG["ROUNDS_GRID"]:
        P, R = signshift_projection(d["X"][tr], d["y"][tr], env[tr], d["K"], rounds)
        if R.shape[1] == 0 or (out and out[-1][2].shape[1] == R.shape[1]):
            continue
        out.append(({"rounds": rounds, "removed": int(R.shape[1])}, P, R))
    return out


def method_signshift_proj(d, tr, projs):
    out = []
    for hp, P, _ in projs:
        for l2 in CFG["L2_GRID"]:
            m = fit_linear(d["X"][tr] @ P, d["y"][tr], d["K"], l2)
            out.append(({**hp, "l2": l2}, Linear(P @ m.W, m.b)))
    return out


def method_signshift_pen(d, tr, env):
    """Penalty variant: in a basis whose first columns are the candidate directions, each
    candidate is penalised by l2 * (1 + λ(1 − s))."""
    Q, s, _ = reversal_directions(d["X"][tr], d["y"][tr], env[tr], d["K"])
    if Q is None:
        return []
    D, r = d["X"].shape[1], Q.shape[1]
    B = np.linalg.qr(np.concatenate([Q, np.random.default_rng(0).normal(size=(D, D))], 1))[0][:, :D]
    B = B.astype(np.float32)
    B[:, :r] = Q
    Xr = d["X"][tr] @ B
    out = []
    for lam in CFG["LAMBDA_GRID"]:
        scale = np.ones(D, dtype=np.float32)
        scale[:r] = 1.0 / np.sqrt(1.0 + lam * (1.0 - s))
        for l2 in CFG["L2_GRID"]:
            m = fit_linear(Xr, d["y"][tr], d["K"], l2, scale=scale)
            out.append(({"lambda": lam, "directions": int(r), "l2": l2}, Linear(B @ m.W, m.b)))
    return out


def method_signshift_coord(d, tr, s):
    out = []
    for tau in CFG["TAU_GRID"]:
        keep = (s >= tau).astype(np.float32)
        if keep.sum() == 0:
            keep[np.argmax(s)] = 1.0
        for l2 in CFG["L2_GRID"]:
            out.append(({"tau": tau, "removed": int((keep == 0).sum()), "l2": l2},
                        fit_linear(d["X"][tr], d["y"][tr], d["K"], l2, scale=keep)))
    return out


def dfr(d, val, seed, P=None):
    """DFR on validation data. The l2 strength is chosen on one half of the validation set, the
    model is refitted on all of it; each fit averages DFR_SUBSAMPLES group-balanced subsamples.
    Returns (hyperparameters, model, worst-group accuracy on the held-out half)."""
    rng = np.random.default_rng(seed)
    Xd = d["X"] if P is None else d["X"] @ P
    idx = np.where(val)[0]
    half = rng.random(len(idx)) < 0.5
    A, B = idx[half], idx[~half]
    bal = d["gid"] * d["K"] + d["y"]
    mask_B = np.zeros(len(d["y"]), dtype=bool)
    mask_B[B] = True
    G_B = eval_groups(d, mask_B)

    def balanced_fit(rows, l2):
        groups = [rows[bal[rows] == g] for g in np.unique(bal[rows])]
        n = min(len(g) for g in groups)
        Ws, bs = [], []
        for _ in range(CFG["DFR_SUBSAMPLES"]):
            sub = np.concatenate([rng.choice(g, n, replace=False) for g in groups])
            m = fit_linear(Xd[sub], d["y"][sub], d["K"], l2)
            Ws.append(m.W)
            bs.append(m.b)
        W = np.mean(Ws, 0)
        return Linear(W if P is None else P @ W, np.mean(bs, 0))

    scores = [(metrics(balanced_fit(A, l2), d["X"], d["y"], G_B)["worst"], l2) for l2 in CFG["L2_GRID"]]
    held_out, best = max(scores)
    return {"l2": best}, balanced_fit(idx, best), held_out

# %% [markdown]
# ## 6. Experiment protocol
#
# For one dataset and backbone:
#
# 1. **Measurement** on the full training set: per-coordinate stability, the sign-reversing
#    directions found by SignShift, and the share of ERM weight on them.
# 2. **Main comparison**: for each seed, every method is fitted on a random 90% of the training set,
#    hyperparameters are selected as described in Section 5, and the test metrics and test
#    predictions of the selected model are stored.
# 3. **Ablations**: number of rounds, per-coordinate threshold, and (with three or more training
#    environments) the number of environments used to detect directions.
#
# Output: `results/<dataset>__<backbone>__<VERSION>.json` and `..._predictions.npz`.

# %%
def run_experiment(dataset, backbone):
    tag = f"{dataset}__{backbone}__{CFG['VERSION']}"
    res_path = os.path.join(RES_DIR, f"{tag}.json")
    pred_path = os.path.join(RES_DIR, f"{tag}_predictions.npz")
    if os.path.exists(res_path) and os.path.exists(pred_path):
        return json.load(open(res_path))
    ensure_embeddings(dataset, backbone)
    d = load_dataset(dataset, backbone)
    X, y, split = d["X"], d["y"], d["split"]
    train_all, val, test = split == "train", split == "val", split == "test"
    G_val, G_test = eval_groups(d, val), eval_groups(d, test)
    weights = train_group_weights(d, train_all)
    val_wga = lambda m: metrics(m, X, y, G_val)["worst"]
    val_avg = lambda m: metrics(m, X, y, G_val)["avg"]
    t0 = time.time()

    # 1. measurement on the full training set
    env_all = make_envs(d, train_all)
    res = dict(dataset=dataset, backbone=backbone, version=CFG["VERSION"], n=int(len(y)),
               n_train=int(train_all.sum()), n_val=int(val.sum()), n_test=int(test.sum()),
               dims=int(X.shape[1]), classes=d["K"], envs=valid_envs(y[train_all], env_all[train_all]),
               seeds=CFG["SEEDS"], methods={})
    s_full, rev_full = coordinate_scores(X[train_all], y[train_all], env_all[train_all], d["K"])
    erm_full = select(method_erm(d, train_all), val_wga)[1]
    if s_full is not None:
        _, s1, _ = reversal_directions(X[train_all], y[train_all], env_all[train_all], d["K"])
        _, R_full = signshift_projection(X[train_all], y[train_all], env_all[train_all], d["K"],
                                         max(CFG["ROUNDS_GRID"]))
        res["measurement"] = dict(
            coord_scores=np.round(s_full, 4).tolist(),
            coord_frac_unstable=float((s_full < CFG["UNSTABLE_TAU"]).mean()),
            coord_frac_significant_reversal=float(rev_full.mean()),
            coord_erm_reliance=coordinate_reliance(erm_full, s_full),
            candidate_scores_round1=np.round(s1, 4).tolist(),
            n_reversal_directions=int(R_full.shape[1]),
            erm_reliance=subspace_reliance(erm_full, R_full))

    # 2. main comparison
    preds = {}
    for k, seed in enumerate(CFG["SEEDS"]):
        tr = train_all & (np.random.default_rng(seed).random(len(y)) < CFG["TRAIN_FRAC"])
        env = make_envs(d, tr)
        runs = {}
        runs["ERM"] = select(method_erm(d, tr), val_wga)
        runs["GroupDRO"] = select(method_groupdro(d, tr, seed), val_wga)
        runs["JTT"] = select(method_jtt(d, tr), val_wga)
        hp, m, _ = dfr(d, val, seed)
        runs["DFR"] = (hp, m)
        if len(np.unique(env[tr])) >= 2:
            runs["IRM"] = select(method_irm(d, tr, env, seed, runs["ERM"][1]), val_wga)
            isr = method_isr(d, tr, env)
            if isr:
                runs["ISR-Mean"] = select(isr, val_wga)
        projs = signshift_projections(d, tr, env)
        if projs:
            runs["SignShift-proj"] = select(method_signshift_proj(d, tr, projs), val_wga)
            # number of rounds chosen on DFR's held-out validation half (not on data DFR trained on)
            best = max((dfr(d, val, seed, P=P) + (hp_p,) for hp_p, P, _ in projs), key=lambda r: r[2])
            runs["SignShift+DFR"] = ({**best[3], **best[0]}, best[1])
        pen = method_signshift_pen(d, tr, env)
        if pen:
            runs["SignShift-pen"] = select(pen, val_wga)
        s_seed, _ = coordinate_scores(X[tr], y[tr], env[tr], d["K"])
        if s_seed is not None:
            runs["SignShift-coord"] = select(method_signshift_coord(d, tr, s_seed), val_wga)
        env_inf = make_envs(d, tr, mode="inferred", seed=seed)
        runs["ERM (no GL)"] = select(method_erm(d, tr), val_avg)
        projs_inf = signshift_projections(d, tr, env_inf)
        if projs_inf:
            runs["SignShift (no GL)"] = select(method_signshift_proj(d, tr, projs_inf), val_avg)

        for name, (hp, model) in runs.items():
            mt, mv = metrics(model, X, y, G_test, weights), metrics(model, X, y, G_val, weights)
            rec = dict(seed=seed, hp=hp, test_worst=mt["worst"], test_avg=mt["avg"], test_avg_w=mt["avg_w"],
                       val_worst=mv["worst"], val_avg=mv["avg"], test_groups=mt["groups"])
            if (split == "id_val").any():
                rec["id_val_avg"] = metrics(model, X, y, [("all", split == "id_val")])["avg"]
            res["methods"].setdefault(name, []).append(rec)
            preds.setdefault(name, {})[seed] = model.predict(X[test]).astype(np.int16)
        print(f"[{dataset}/{backbone}] seed {k + 1}/{len(CFG['SEEDS'])} ({(time.time() - t0) / 60:.1f} min)")

    # 3. ablations (full training set, l2 of the selected ERM)
    if s_full is not None:
        l2 = select(method_erm(d, train_all), val_wga)[0]["l2"]
        rows = []
        for rounds in range(max(CFG["ROUNDS_GRID"]) + 1):
            P, R = signshift_projection(X[train_all], y[train_all], env_all[train_all], d["K"], rounds)
            m = fit_linear(X[train_all] @ P, y[train_all], d["K"], l2)
            mt = metrics(Linear(P @ m.W, m.b), X, y, G_test, weights)
            rows.append(dict(rounds=rounds, removed=int(R.shape[1]), test_worst=mt["worst"], test_avg_w=mt["avg_w"]))
        res["ablation_rounds"] = rows
        rows = []
        for tau in np.round(np.linspace(0.0, 0.9, 10), 2):
            keep = (s_full >= tau).astype(np.float32)
            if keep.sum() == 0:
                continue
            mt = metrics(fit_linear(X[train_all], y[train_all], d["K"], l2, scale=keep), X, y, G_test, weights)
            rows.append(dict(tau=float(tau), removed=int((keep == 0).sum()), test_worst=mt["worst"],
                             test_avg_w=mt["avg_w"]))
        res["ablation_coordinate"] = rows
    env_ids = np.unique(env_all[train_all])
    if len(env_ids) >= 3 and s_full is not None:
        rows = []
        for n_env in range(2, len(env_ids) + 1):
            scores = []
            for rep in range(3):
                pick = np.random.default_rng(rep).choice(env_ids, n_env, replace=False)
                sub = train_all & np.isin(env_all, pick)
                P, _ = signshift_projection(X[sub], y[sub], env_all[sub], d["K"], max(CFG["ROUNDS_GRID"]))
                fits = []
                for l2_ in CFG["L2_GRID"]:
                    f_ = fit_linear(X[train_all] @ P, y[train_all], d["K"], l2_)
                    fits.append(({"l2": l2_}, Linear(P @ f_.W, f_.b)))
                scores.append(metrics(select(fits, val_wga)[1], X, y, G_test)["worst"])
            rows.append(dict(n_envs=n_env, test_worst=float(np.mean(scores))))
        res["ablation_n_envs"] = rows

    res["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(res_path, "w"), indent=1)
    np.savez_compressed(pred_path, y=y[test], **{f"{m}|{s}": p for m, ps in preds.items() for s, p in ps.items()},
                        **{f"group|{g}": msk[test] for g, msk in G_test})
    return res

# %% [markdown]
# ## 7. Implementation check on synthetic data
#
# The synthetic embeddings contain one known spurious subspace. A correct implementation should
# find one sign-reversing direction, and SignShift should then match the group-robust baselines.
# These numbers check the code; they are not evidence about real data.

# %%
SYN = run_experiment("synthetic", "raw")
print("synthetic check, test worst-group accuracy (%):")
for _name, _recs in SYN["methods"].items():
    print(f"  {_name:20s} {100 * np.mean([r['test_worst'] for r in _recs]):5.1f}")
print("sign-reversing directions found:", SYN["measurement"]["n_reversal_directions"])

# %% [markdown]
# ## 8. Experiments on real data

# %%
RESULTS = {}
for ds_name in DATASETS:
    for bb in BACKBONES[SPECS[ds_name]["modality"]]:
        RESULTS[(ds_name, bb)] = run_experiment(ds_name, bb)

# %% [markdown]
# ## 9. Results
#
# ### 9.1 Main table
#
# Test accuracy (%), mean ± standard deviation over seeds. *Average* is weighted by training group
# proportions for (attribute × label) datasets, as is standard for Waterbirds; otherwise it is the
# plain test accuracy. For Camelyon17 the single test hospital is one group, so worst-group equals
# average accuracy.

# %%
ORDER = ["ERM", "GroupDRO", "JTT", "IRM", "ISR-Mean", "DFR", "SignShift-proj", "SignShift-pen",
         "SignShift+DFR", "SignShift-coord", "ERM (no GL)", "SignShift (no GL)"]
REAL = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RES_DIR, f"*__{CFG['VERSION']}.json")))
        if not os.path.basename(p).startswith("synthetic")]


def mean_std(recs, key):
    v = 100 * np.array([r[key] for r in recs])
    return v.mean(), v.std()


lines = []
for r in REAL:
    lines.append(f"\n{r['dataset']} / {r['backbone']}  (n_train {r['n_train']:,}, environments {len(r['envs'])})")
    lines.append(f"  {'method':20s} {'worst-group':>15s} {'average':>15s}")
    for name in ORDER:
        if name in r["methods"]:
            wm, ws = mean_std(r["methods"][name], "test_worst")
            am, as_ = mean_std(r["methods"][name], "test_avg_w")
            lines.append(f"  {name:20s} {wm:8.1f} ± {ws:4.1f} {am:8.1f} ± {as_:4.1f}")
print("\n".join(lines))
with open(os.path.join(RES_DIR, f"main_table_{CFG['VERSION']}.txt"), "w") as fh:
    fh.write("\n".join(lines))

# %% [markdown]
# ### 9.2 Paired comparisons
#
# Difference in test worst-group accuracy (method A − method B, percentage points), averaged over
# seeds. The 95% interval comes from a bootstrap that resamples test examples within each evaluation
# group (the same resample for both methods and all seeds), so it reflects test-set uncertainty for
# the paired comparison. *Seeds won* counts seeds where A has the higher worst-group accuracy.

# %%
PAIRS = [("SignShift+DFR", "DFR"), ("SignShift-proj", "ISR-Mean"), ("SignShift-proj", "ERM"),
         ("SignShift-pen", "ERM")]


def paired_bootstrap(pred_file, a, b, n_boot, seed=0):
    f = np.load(pred_file)
    y = f["y"]
    groups = [f[k] for k in f.files if k.startswith("group|")]
    seeds = sorted({k.split("|")[1] for k in f.files if k.startswith(f"{a}|")}
                   & {k.split("|")[1] for k in f.files if k.startswith(f"{b}|")})
    if not seeds:
        return None
    ca = np.stack([f[f"{a}|{s}"] == y for s in seeds])          # (seeds, n_test)
    cb = np.stack([f[f"{b}|{s}"] == y for s in seeds])
    wga = lambda c, idxs: np.min([c[:, ix].mean(1) for ix in idxs], axis=0)   # per seed
    base = [np.where(g)[0] for g in groups if g.any()]
    point = 100 * (wga(ca, base) - wga(cb, base))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idxs = [rng.choice(ix, len(ix)) for ix in base]
        boot[i] = 100 * (wga(ca, idxs) - wga(cb, idxs)).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(diff=float(point.mean()), lo=float(lo), hi=float(hi), wins=int((point > 0).sum()), n=len(seeds))


paired_lines = [f"{'dataset / backbone':28s} {'A − B':32s} {'diff':>6s} {'95% CI':>17s} {'seeds won':>10s}"]
for r in REAL:
    pf = os.path.join(RES_DIR, f"{r['dataset']}__{r['backbone']}__{CFG['VERSION']}_predictions.npz")
    for a, b in PAIRS:
        pb = paired_bootstrap(pf, a, b, CFG["BOOTSTRAP"])
        if pb:
            paired_lines.append(f"{r['dataset'] + ' / ' + r['backbone']:28s} {a + ' − ' + b:32s} "
                                f"{pb['diff']:6.1f} [{pb['lo']:6.1f}, {pb['hi']:6.1f}] {pb['wins']:>5d}/{pb['n']}")
print("\n".join(paired_lines))
with open(os.path.join(RES_DIR, f"paired_tests_{CFG['VERSION']}.txt"), "w") as fh:
    fh.write("\n".join(paired_lines))

# %% [markdown]
# ### 9.3 Figure 1: measurement
#
# Per-coordinate stability scores (basis-dependent, descriptive). Each title also reports the
# number of sign-reversing directions SignShift finds and the share of ERM weight on them.

# %%
with_m = [r for r in REAL if r.get("measurement")]
if with_m:
    fig, axes = plt.subplots(1, len(with_m), figsize=(3.8 * len(with_m), 3.1), squeeze=False)
    for ax, r in zip(axes[0], with_m):
        m = r["measurement"]
        ax.hist(m["coord_scores"], bins=20, range=(0, 1), color="#2a78d6")
        ax.axvline(CFG["UNSTABLE_TAU"], color="#eb6834", ls="--", lw=1)
        ax.set_title(f"{r['dataset']} / {r['backbone']}\n{m['n_reversal_directions']} reversing direction(s); "
                     f"ERM weight on them {100 * m['erm_reliance']:.1f}%", fontsize=8)
        ax.set(xlabel="per-coordinate stability", ylabel="PCA directions")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"figure1_measurement_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ### 9.4 Diagnosis
#
# Share of ERM weight on the sign-reversing directions vs the ERM gap between average and
# worst-group accuracy, one point per real dataset and backbone. Correlations are shown only with
# at least five points and remain descriptive at this sample size.

# %%
pts = [(100 * r["measurement"]["erm_reliance"],
        100 * np.mean([e["test_avg_w"] - e["test_worst"] for e in r["methods"]["ERM"]]),
        f"{r['dataset']}/{r['backbone']}") for r in with_m]
if len(pts) >= 2:
    xs, ys_ = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(xs, ys_, color="#0b3f8a")
    for x_, y_, lab in pts:
        ax.annotate(lab, (x_, y_), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="ERM weight on sign-reversing directions (%)", ylabel="ERM average − worst-group (points)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"diagnosis_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
    plt.show()
    if len(pts) >= 5:
        from scipy.stats import spearmanr
        print(f"Spearman rho = {spearmanr(xs, ys_)[0]:.2f} (n = {len(pts)})")

# %% [markdown]
# ### 9.5 Ablations

# %%
abl = [r for r in REAL if r.get("ablation_rounds")]
if abl:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for r in abl:
        lab = f"{r['dataset']}/{r['backbone']}"
        axes[0].plot([p["rounds"] for p in r["ablation_rounds"]],
                     [100 * p["test_worst"] for p in r["ablation_rounds"]], marker="o", ms=3, label=lab)
        axes[1].plot([p["tau"] for p in r["ablation_coordinate"]],
                     [100 * p["test_worst"] for p in r["ablation_coordinate"]], marker="o", ms=3, label=lab)
    axes[0].set(xlabel="SignShift rounds (0 = ERM)", ylabel="test worst-group accuracy (%)", title="Rounds of removal")
    axes[1].set(xlabel="per-coordinate threshold τ", ylabel="test worst-group accuracy (%)",
                title="Per-coordinate scores (ablation)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"ablations_{CFG['VERSION']}.png"), dpi=150, bbox_inches="tight")
    plt.show()
for r in REAL:
    if r.get("ablation_n_envs"):
        print(f"{r['dataset']}/{r['backbone']}: test worst-group accuracy by number of training environments "
              + ", ".join(f"{row['n_envs']}: {100 * row['test_worst']:.1f}" for row in r["ablation_n_envs"]))
