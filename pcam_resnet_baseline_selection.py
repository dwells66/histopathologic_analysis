"""
Metastasis detector for PatchCamelyon (PCam): ResNet-18 / 34 / 50
=======================================================================

PCam: 327,680 colour patches (96x96 px) from H&E-stained lymph node sections
(derived from Camelyon16). Each patch has a binary label:
    0 = no metastatic tissue
    1 = metastatic tissue in the CENTRE 32x32 region of the patch
Official splits: train 262,144 / valid 32,768 / test 32,768 (roughly 50/50 classes).
Dataset page: https://github.com/basveeling/pcam

Each model is pretrained on ImageNet (torchvision weights). Its 1000-class
final layer is replaced by a single-logit binary head:
Dropout -> Linear(n_features, 1).

ARCHITECTURES (choose with --arch)
----------------------------------
    arch        params   features  blocks         notes
    resnet18    11.7M    512       BasicBlock     fastest and least prone to overfitting;
                                   [2, 2, 2, 2]   the baseline, and the cheapest model for
                                                  trying settings (LR, --img-size, epochs)
    resnet34    21.8M    512       BasicBlock     light and fast; often close to the
                                   [3, 4, 6, 3]   deeper models, especially at --img-size 96
    resnet50    25.6M    2048      Bottleneck     the classic choice
                                   [3, 4, 6, 3]
With small patches and a lot of data, deeper is not automatically better on
PCam, so it is worth comparing all three under the same settings (see
"COMPARING MODELS" below).

    *** For research use only. Not a validated diagnostic tool; do not use
    *** it to make clinical decisions.

SETUP
-----
    pip install torch torchvision pillow h5py gdown
For GPU support, get the exact torch install command for your CUDA version
from https://pytorch.org/get-started/locally/

GETTING THE DATA
----------------
Option A, automatic (about 7.5 GB compressed, from Google Drive):
    python pcam_resnet_baseline_selection.py download --root data/

Option B, manual (use this if Google Drive refuses with a quota error):
download the 6 .h5.gz files from https://github.com/basveeling/pcam, unzip
them (gunzip *.gz), and put them in data/pcam/ so you have:
    data/pcam/camelyonpatch_level_2_split_train_x.h5
    data/pcam/camelyonpatch_level_2_split_train_y.h5
    data/pcam/camelyonpatch_level_2_split_valid_x.h5
    data/pcam/camelyonpatch_level_2_split_valid_y.h5
    data/pcam/camelyonpatch_level_2_split_test_x.h5
    data/pcam/camelyonpatch_level_2_split_test_y.h5
Keep the official train/valid/test splits as they are; don't reshuffle
patches between them.

USAGE  (replace resnet50 with any arch from the table)
-----
    # 0. Quick smoke test (a few minutes): small subsets, 1 epoch
    python pcam_resnet_baseline_selection.py train --arch resnet50 --root data/ --epochs 1 \
        --max-train 5000 --max-val 2000

    # 1. Stage 1: train only the new head (backbone frozen)
    #    -> saves pcam_resnet50.pth
    python pcam_resnet_baseline_selection.py train --arch resnet50 --root data/ --epochs 1

    # 2. Stage 2: continue from stage 1, fine-tune the whole network
    python pcam_resnet_baseline_selection.py train --arch resnet50 --root data/ --epochs 8 --unfreeze \
        --lr 1e-4 --resume pcam_resnet50.pth --out pcam_resnet50_full.pth

    # 3. Final, one-time evaluation on the official test split
    #    (the architecture is stored in the checkpoint, so no --arch needed)
    python pcam_resnet_baseline_selection.py test --root data/ --model pcam_resnet50_full.pth

    # Classify your own patch images (one file or a folder; optional CSV)
    python pcam_resnet_baseline_selection.py predict my_patches/ --model pcam_resnet50_full.pth --csv out.csv

    # List the available architectures
    python pcam_resnet_baseline_selection.py archs

COMPARING MODELS
----------------
Train each model with identical settings, then test each checkpoint, e.g.:
    for a in resnet18 resnet34 resnet50; do
        python pcam_resnet_baseline_selection.py train --arch $a --root data/ --epochs 1
        python pcam_resnet_baseline_selection.py train --arch $a --root data/ --epochs 8 --unfreeze \
            --lr 1e-4 --resume pcam_$a.pth --out pcam_${a}_full.pth
    done
    for a in resnet18 resnet34 resnet50; do
        python pcam_resnet_baseline_selection.py test --root data/ --model pcam_${a}_full.pth \
            --results-csv comparison.csv
    done
`--results-csv` adds one row per model to a single CSV, starting with the
three assessment metrics (accuracy, nll, auc) and followed by the
operating-point metrics, so the models are easy to compare. Choose between
models using the VALIDATION metrics (printed during training). Run `test`
only once, at the end, so the test split stays an honest estimate.

SPEED
-----
One epoch over all 262k training patches is a lot of compute. Options:
  --img-size 224  (default) upsamples 96 -> 224, the size ImageNet weights
                  were trained at; usually the most accurate.
  --img-size 96   native size, about 5x faster; usually a little less accurate.
  --max-train N   train on a random subset of N patches.
  Mixed precision is used automatically on NVIDIA GPUs.
Expect hours, not minutes, for full-size runs at 224 px on a single GPU.
Training on a CPU only is practical for the smoke test.

INTERRUPTED RUNS (e.g. Colab disconnects)
-----------------------------------------
After every epoch, training saves its full state (weights, optimizer,
learning-rate schedule, best score) to <out>_last.pth, next to --out.
If a run is interrupted, re-run EXACTLY the same command: it continues from
the epoch after the last completed one. Add --restart to start over instead.
Only whole epochs are saved, so a partly finished epoch is redone.

NO RANDOM CROPPING
------------------
A PCam label depends only on the centre 32x32 px. A random crop or shift
could move the tumour out of that region and make the label wrong, so this
script resizes whole patches and only uses label-safe augmentations:
90-degree rotations, flips, and colour jitter (to simulate stain variation).

MODEL ASSESSMENT METRICS
------------------------
Every model is assessed on three metrics, reported after each epoch (on the
validation split), by `test` (on the test split), and in --results-csv:
    accuracy  fraction of patches classified correctly at the standard 0.5
              probability threshold. Higher is better.
    NLL       negative log-likelihood: mean binary cross-entropy (natural log)
              of the true labels under the model's predicted probabilities.
              It rewards confident correct predictions and heavily penalises
              confident mistakes, so it measures calibration as well as
              correctness. Lower is better; 0.693 = always guessing 50/50.
              Reported without class weighting, so it is comparable across
              models.
    AUC       area under the ROC curve: the probability that a random
              metastatic patch scores higher than a random normal one.
              Threshold-free. 0.5 = chance, 1.0 = perfect.
The best epoch is chosen by validation AUC by default; use
--select-by accuracy or --select-by nll to choose by another metric.

OPERATING POINT (secondary)
---------------------------
Missing a metastasis is usually worse than a false alarm. After training, the
script also picks the probability threshold that reaches a target SENSITIVITY
on the validation split (default 95%, set with --target-sensitivity). It
saves that threshold in the checkpoint; `predict` uses it, and `test`
reports sensitivity, specificity and precision at it.
    sensitivity = metastatic patches flagged / all metastatic patches
    specificity = normal patches cleared / all normal patches

RESNET SOURCE CODE (torchvision)
--------------------------------
https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
`BasicBlock` is used by ResNet-18 and ResNet-34, `Bottleneck` by ResNet-50.
"""

import argparse
import csv
import math
import os
import random
import time
from contextlib import nullcontext

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset

LABEL_NAMES = {0: "no metastasis", 1: "METASTASIS"}
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet normalization

# Our split names -> PCam file names and torchvision split names
PCAM_FILE_SPLIT = {"train": "train", "val": "valid", "test": "test"}

# Data-loading worker processes: one per CPU core, at most 8.
# (Free Colab has 2 cores; more workers than cores just slows things down.)
DEFAULT_WORKERS = min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2))


def get_device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # pick the fastest conv algorithms (fixed input size)
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")  # Apple Silicon
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# PCam data
# ---------------------------------------------------------------------------
def download_pcam(root, keep_gz=False):
    """Download all three PCam splits from Google Drive (needs gdown) and unzip
    them in streaming chunks.

    torchvision's own PCAM(download=True) unzips by reading the whole file into
    memory; the 7+ GB training-images file then crashes low-RAM machines such as
    free Colab and leaves an empty .h5 behind. This version streams instead,
    skips files that are already complete, and reuses an existing verified .gz.
    """
    import gzip
    import shutil
    from torchvision.datasets import PCAM
    from torchvision.datasets.utils import download_file_from_google_drive

    base = os.path.join(root, "pcam")
    os.makedirs(base, exist_ok=True)
    for split in ("train", "val", "test"):
        # PCAM._FILES[split] = {"images": (name, gdrive_id, md5), "targets": (...)}
        for file_name, file_id, md5 in PCAM._FILES[split].values():
            h5_path = os.path.join(base, file_name)
            if os.path.exists(h5_path) and os.path.getsize(h5_path) > 0:
                print(f"[ok]   {file_name} already present")
                continue

            gz_name = file_name + ".gz"
            gz_path = os.path.join(base, gz_name)
            print(f"[get]  {gz_name} (skipped if already downloaded and verified)", flush=True)
            download_file_from_google_drive(file_id, base, filename=gz_name, md5=md5)

            print(f"[unzip] {gz_name} -> {file_name}", flush=True)
            tmp_path = h5_path + ".part"  # never leave a half-written .h5 behind
            with gzip.open(gz_path, "rb") as src, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)  # 16 MB chunks
            os.replace(tmp_path, h5_path)
            if not keep_gz:
                os.remove(gz_path)  # free disk space once unzipped
            print(f"[ok]   {file_name} ({os.path.getsize(h5_path) / 1e9:.2f} GB)", flush=True)
    print(f"Done. Files are in {base}")


class PCamH5(Dataset):
    """Reads PCam straight from its HDF5 files.

    torchvision's PCAM class reopens the .h5 file for every single image.
    This class keeps one open file handle per DataLoader worker, which is
    much faster for 262k images.
    """

    def __init__(self, root, split, transform=None):
        import h5py
        name = PCAM_FILE_SPLIT[split]
        base = os.path.join(root, "pcam")
        self.x_path = os.path.join(base, f"camelyonpatch_level_2_split_{name}_x.h5")
        y_path = os.path.join(base, f"camelyonpatch_level_2_split_{name}_y.h5")
        for p in (self.x_path, y_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"{p} not found. Run `python pcam_resnet_baseline_selection.py download --root {root}` "
                    f"or place the unzipped .h5 files there (see the top of this file).")
        with h5py.File(y_path, "r") as f:
            self.targets = f["y"][:].reshape(-1).astype("int64").tolist()  # stored as (N,1,1,1)
        self.transform = transform
        self._x = None  # opened lazily inside each worker process

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        from PIL import Image
        if self._x is None:
            import h5py
            self._x = h5py.File(self.x_path, "r")["x"]
        img = Image.fromarray(self._x[idx]).convert("RGB")  # 96x96x3 uint8
        if self.transform:
            img = self.transform(img)
        return img, self.targets[idx]


def subset(ds, max_n, seed=0):
    """Random subset of at most max_n items (keeps a .targets list)."""
    if not max_n or max_n >= len(ds):
        return ds
    idx = random.Random(seed).sample(range(len(ds)), max_n)
    sub = Subset(ds, idx)
    sub.targets = [ds.targets[i] for i in idx]
    return sub


def make_loader(ds, batch_size, shuffle, num_workers):
    extra = {"persistent_workers": True, "prefetch_factor": 4} if num_workers > 0 else {}
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(), **extra)


# ---------------------------------------------------------------------------
# Transforms (label-safe for PCam: no cropping or shifting)
# ---------------------------------------------------------------------------
class RandomRotate90:
    """Rotate by 0/90/180/270 degrees. Tissue has no 'up', and the centre
    region stays in the centre, so the label is unchanged."""

    def __call__(self, img):
        k = random.randint(0, 3)
        return img.rotate(90 * k) if k else img


# SPEED NOTE: the CPU only does the cheap, label-safe augmentations on the
# small native 96x96 patch and hands over uint8 tensors. Upscaling to
# --img-size and normalisation happen on the GPU in gpu_preprocess(). This
# keeps the CPU (only 2 cores on free Colab) from being the bottleneck.

def train_transform():
    from torchvision import transforms
    return transforms.Compose([
        RandomRotate90(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.04),
        transforms.PILToTensor(),  # uint8 [3, 96, 96]
    ])


def eval_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((96, 96)),  # no-op for PCam patches; fixes other image sizes
        transforms.PILToTensor(),
    ])


_NORM_CACHE = {}


def gpu_preprocess(images, img_size, device):
    """uint8 batch [B,3,96,96] -> normalised float batch at img_size, on device."""
    x = images.to(device, non_blocking=True).float().div_(255)
    if x.shape[-1] != img_size:
        x = nn.functional.interpolate(x, size=(img_size, img_size),
                                      mode="bilinear", align_corners=False)
    if device not in _NORM_CACHE:
        _NORM_CACHE[device] = (torch.tensor(MEAN, device=device).view(1, 3, 1, 1),
                               torch.tensor(STD, device=device).view(1, 3, 1, 1))
    mean, std = _NORM_CACHE[device]
    x = (x - mean) / std
    return x.contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------------------
# Model: ResNet backbone + binary head
# ---------------------------------------------------------------------------
# torchvision ResNet constructors and their ImageNet weights
ARCHS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights),
    "resnet34": (torchvision.models.resnet34, torchvision.models.ResNet34_Weights),
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights),
}


def build_binary_head(in_features, dropout=0.2):
    """ResNet features (512 for resnet18/34, 2048 for resnet50) -> 1 logit.
    sigmoid(logit) = P(metastasis). No sigmoid in the model: BCEWithLogitsLoss
    applies it internally, which is numerically more stable."""
    return nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))


def build_model(arch="resnet50", pretrained=True, freeze_backbone=True):
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {list(ARCHS)}")
    constructor, weights_enum = ARCHS[arch]
    model = constructor(weights=weights_enum.DEFAULT if pretrained else None)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    # All torchvision ResNets keep their final layer in `.fc`.
    model.fc = build_binary_head(model.fc.in_features)  # created after freezing -> trainable
    return model


def list_archs():
    print(f"{'arch':<11} {'params':>8} {'features':>9}")
    for name in ARCHS:
        m = build_model(name, pretrained=False, freeze_backbone=False)
        n_params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"{name:<11} {n_params:>7.1f}M {m.fc[1].in_features:>9}")


def autocast_for(device):
    """Mixed precision on NVIDIA GPUs (faster, less memory); off elsewhere."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_logits(model, loader, device, img_size):
    """Run the model over a split; return raw logits and true labels (on CPU)."""
    model.eval()
    logits, labels = [], []
    for images, y in loader:
        with autocast_for(device):
            out = model(gpu_preprocess(images, img_size, device)).squeeze(1)
        logits.append(out.float().cpu())
        labels.append(torch.as_tensor(y))
    return torch.cat(logits), torch.cat(labels)


def negative_log_likelihood(logits, labels):
    """Mean binary NLL (cross-entropy, natural log) of the true labels.
    Computed from logits for numerical stability, and UNweighted (no
    pos_weight), so it is comparable across models and with other work.
    Lower is better; 0.693 = always predicting 50/50."""
    return nn.functional.binary_cross_entropy_with_logits(logits, labels.float()).item()


def core_metrics(logits, labels):
    """The three model-assessment metrics:
    accuracy at the standard 0.5 threshold, NLL, and ROC AUC."""
    probs = torch.sigmoid(logits)
    return {
        "accuracy": ((probs >= 0.5).long() == labels).float().mean().item(),
        "nll": negative_log_likelihood(logits, labels),
        "auc": roc_auc(probs, labels),
    }


# Which direction is "better" for each selection metric
SELECT_HIGHER_IS_BETTER = {"auc": True, "accuracy": True, "nll": False}


def roc_auc(probs, labels):
    """ROC AUC by the rank-sum (Mann-Whitney) formula; ties get average rank."""
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = torch.unique(probs, return_inverse=True, return_counts=True)
    avg_rank = torch.cumsum(counts, 0).double() - (counts.double() - 1) / 2
    rank_sum_pos = avg_rank[inverse][labels == 1].sum().item()
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def metrics_at(probs, labels, threshold):
    preds = (probs >= threshold).long()
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    return {
        "threshold": threshold,
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
        "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1),
        "auc": roc_auc(probs, labels),
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
    }


def threshold_for_sensitivity(probs, labels, target):
    """Highest threshold that still flags at least `target` of the positives
    (highest = fewest false alarms while meeting the sensitivity goal)."""
    pos = probs[labels == 1].sort(descending=True).values
    if len(pos) == 0:
        return 0.5
    k = max(1, math.ceil(target * len(pos)))
    return pos[k - 1].item()


def print_report(title, core, op):
    """core: output of core_metrics; op: output of metrics_at (operating point)."""
    c = op["confusion"]
    print(title)
    print("  Model assessment")
    print(f"    accuracy (threshold 0.5)  {core['accuracy']:.2%}")
    print(f"    negative log-likelihood   {core['nll']:.4f}   (lower is better)")
    print(f"    AUC                       {core['auc']:.4f}")
    print(f"  Operating point (threshold {op['threshold']:.4f})")
    print(f"    sensitivity  {op['sensitivity']:.2%}   (missed metastases: {c['FN']})")
    print(f"    specificity  {op['specificity']:.2%}   (false alarms: {c['FP']})")
    print(f"    precision    {op['precision']:.2%}")
    print(f"    accuracy     {op['accuracy']:.2%}")
    print(f"    confusion    TP={c['TP']} FP={c['FP']} TN={c['TN']} FN={c['FN']}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def atomic_save(obj, path):
    """Write to a temporary file, then rename. A disconnect mid-save can then
    never leave a corrupted checkpoint behind (important on Colab + Drive)."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def last_checkpoint_path(out_path):
    """Full training state after the most recent epoch, used to continue."""
    return os.path.splitext(out_path)[0] + "_last.pth"


# Settings that must match for a run to be continued from its _last checkpoint
RESUME_MUST_MATCH = ("arch", "unfreeze", "epochs", "lr", "optimizer", "weight_decay", "momentum",
                     "img_size", "select_by",
                     "max_train", "seed")


# Values assumed for _last checkpoints saved before an option existed
SETTING_DEFAULTS = {"optimizer": "adamw", "weight_decay": 1e-4, "momentum": 0.0}

# Default weight decay per optimizer (used when --weight-decay is not given)
DEFAULT_WEIGHT_DECAY = {"adamw": 1e-4, "adam": 0.0, "sgd": 0.0}


def build_optimizer(params, args):
    """SGD: plain stochastic gradient descent, w <- w - lr * gradient
         (no momentum and no weight decay unless --momentum/--weight-decay are set).
    Adam: adaptive per-weight step sizes with momentum; weight decay, if any, as L2.
    AdamW: Adam with decoupled weight decay."""
    if args.optimizer == "sgd":
        return torch.optim.SGD(params, lr=args.lr, momentum=args.momentum,
                               weight_decay=args.weight_decay)
    if args.optimizer == "adam":
        return torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)


def train(args):
    set_seed(args.seed)
    if args.weight_decay is None:
        args.weight_decay = DEFAULT_WEIGHT_DECAY[args.optimizer]
    device = get_device()
    if args.out is None:
        args.out = f"pcam_{args.arch}.pth"
    print(f"Model: {args.arch}   device: {device}   image size: {args.img_size}px")

    train_ds = subset(PCamH5(args.root, "train", train_transform()), args.max_train, args.seed)
    val_ds = subset(PCamH5(args.root, "val", eval_transform()), args.max_val, args.seed)
    train_loader = make_loader(train_ds, args.batch_size, True, args.workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.workers)

    model = build_model(args.arch, pretrained=True, freeze_backbone=not args.unfreeze)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        if ckpt.get("arch", args.arch) != args.arch:
            raise ValueError(f"{args.resume} is a {ckpt['arch']} checkpoint, "
                             f"but --arch is {args.arch}")
        model.load_state_dict(ckpt["state_dict"])
        print(f"Resumed weights from {args.resume}")
    model.to(device, memory_format=torch.channels_last)  # faster convs with mixed precision

    # PCam is roughly balanced, but compute pos_weight anyway (matters for subsets).
    targets = torch.tensor(train_ds.targets)
    n_pos, n_neg = int((targets == 1).sum()), int((targets == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    print(f"Train: {len(train_ds)} patches ({n_neg} normal, {n_pos} metastatic, "
          f"pos_weight={pos_weight.item():.3f})   Val: {len(val_ds)} patches")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(trainable, args)
    print(f"Optimizer: {args.optimizer}  lr={args.lr}  weight_decay={args.weight_decay}"
          + (f"  momentum={args.momentum}" if args.optimizer == "sgd" else ""))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    higher_better = SELECT_HIGHER_IS_BETTER[args.select_by]
    best_score = -math.inf if higher_better else math.inf
    start_epoch = 1

    # Continue an interrupted run: if <out>_last.pth exists, pick up from the
    # epoch after the last completed one, with the same optimizer, learning-rate
    # schedule and best score. Just re-run the identical command.
    last_path = last_checkpoint_path(args.out)
    if os.path.exists(last_path) and not args.restart:
        last = torch.load(last_path, map_location="cpu")
        saved = {k: last["settings"].get(k, SETTING_DEFAULTS.get(k)) for k in RESUME_MUST_MATCH}
        mismatched = [k for k in RESUME_MUST_MATCH if saved[k] != getattr(args, k)]
        if mismatched:
            raise ValueError(
                f"{last_path} is from a run with different settings ({', '.join(mismatched)}: "
                f"{ {k: saved[k] for k in mismatched} }). Re-run with the same "
                f"settings to continue it, or add --restart to start this run over.")
        model.load_state_dict(last["state_dict"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        scaler.load_state_dict(last["scaler"])
        best_score = last["best_score"]
        start_epoch = last["epoch"] + 1
        print(f"Continuing interrupted run from {last_path}: epochs 1-{last['epoch']} "
              f"already done, best val {args.select_by} so far {best_score:.4f}")
        if start_epoch > args.epochs:
            print("All epochs were already completed.")
    elif args.restart and os.path.exists(last_path):
        print(f"--restart: ignoring {last_path} and starting this run over")

    n_batches = len(train_loader)
    for epoch in range(start_epoch, args.epochs + 1):
        if args.unfreeze:
            model.train()
        else:
            # Frozen backbone: keep its BatchNorm statistics fixed; train only the head.
            model.eval()
            model.fc.train()

        running_loss, seen = 0.0, 0
        t0 = time.time()
        for i, (images, labels) in enumerate(train_loader, 1):
            images = gpu_preprocess(images, args.img_size, device)
            labels = labels.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with autocast_for(device):
                logits = model(images).squeeze(1)
            loss = criterion(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if not math.isfinite(loss.item()):
                raise SystemExit(f"Loss became {loss.item()} at epoch {epoch}, batch {i}: training "
                                 f"diverged. The learning rate ({args.lr}) is too high for "
                                 f"{args.optimizer}; lower --lr and run again with --restart.")
            running_loss += loss.item() * images.size(0)
            seen += images.size(0)
            if i % 50 == 0 or i == n_batches:
                elapsed = time.time() - t0
                eta_min = elapsed / i * (n_batches - i) / 60
                print(f"  epoch {epoch} batch {i}/{n_batches}  loss={running_loss / seen:.4f}  "
                      f"{seen / elapsed:.0f} img/s  epoch ETA {eta_min:.1f} min", flush=True)
        scheduler.step()

        logits, labels = collect_logits(model, val_loader, device, args.img_size)
        core = core_metrics(logits, labels)
        print(f"Epoch {epoch}/{args.epochs}  train_loss={running_loss / seen:.4f}  "
              f"val_acc={core['accuracy']:.2%}  val_NLL={core['nll']:.4f}  "
              f"val_AUC={core['auc']:.4f}")

        score = core[args.select_by]
        if (score > best_score) if higher_better else (score < best_score):
            best_score = score
            thr = threshold_for_sensitivity(torch.sigmoid(logits), labels, args.target_sensitivity)
            atomic_save({
                "arch": args.arch,
                "state_dict": model.state_dict(),
                "threshold": thr,
                "target_sensitivity": args.target_sensitivity,
                "img_size": args.img_size,
                "epoch": epoch,
                "selected_by": args.select_by,
                "optimizer": args.optimizer,
                "momentum": args.momentum,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "val_accuracy": core["accuracy"],
                "val_nll": core["nll"],
                "val_auc": core["auc"],
            }, args.out)
            print(f"  saved best model (by val {args.select_by}) to {args.out}; "
                  f"threshold {thr:.4f} for {args.target_sensitivity:.0%} sensitivity")

        # Full training state after this epoch, so an interrupted run can continue.
        atomic_save({
            "arch": args.arch,
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_score": best_score,
            "settings": {k: getattr(args, k) for k in RESUME_MUST_MATCH},
        }, last_path)

    ckpt = torch.load(args.out, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    logits, labels = collect_logits(model, val_loader, device, args.img_size)
    print_report(f"\nBest model (epoch {ckpt['epoch']}, chosen by val {args.select_by}) "
                 f"on the validation split:",
                 core_metrics(logits, labels),
                 metrics_at(torch.sigmoid(logits), labels, ckpt["threshold"]))
    print("\nThe epoch and threshold were chosen on this validation split; report final "
          "numbers from the test split with the `test` command.")


# ---------------------------------------------------------------------------
# Loading, testing, prediction
# ---------------------------------------------------------------------------
def load_model(path):
    """Rebuild the right ResNet from a checkpoint (the arch is stored in it).
    Returns (model, threshold, img_size, arch)."""
    ckpt = torch.load(path, map_location="cpu")
    arch = ckpt.get("arch", "resnet50")  # older resnet50-only checkpoints had no arch
    model = build_model(arch, pretrained=False, freeze_backbone=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("threshold", 0.5), ckpt.get("img_size", 224), arch


def test(args):
    device = get_device()
    model, saved_thr, img_size, arch = load_model(args.model)
    model.to(device, memory_format=torch.channels_last)  # faster convs with mixed precision
    thr = saved_thr if args.threshold is None else args.threshold
    ds = PCamH5(args.root, "test", eval_transform())
    logits, labels = collect_logits(model, make_loader(ds, args.batch_size, False, args.workers), device, img_size)
    core = core_metrics(logits, labels)
    op = metrics_at(torch.sigmoid(logits), labels, thr)
    print_report(f"{arch} on PCam test split ({len(ds)} patches):", core, op)

    if args.results_csv:
        new_file = not os.path.exists(args.results_csv)
        with open(args.results_csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["checkpoint", "arch", "img_size",
                            "accuracy", "nll", "auc",
                            "threshold", "sensitivity", "specificity", "precision",
                            "accuracy_at_threshold", "TP", "FP", "TN", "FN"])
            c = op["confusion"]
            w.writerow([args.model, arch, img_size,
                        f"{core['accuracy']:.4f}", f"{core['nll']:.4f}", f"{core['auc']:.4f}",
                        f"{thr:.4f}", f"{op['sensitivity']:.4f}", f"{op['specificity']:.4f}",
                        f"{op['precision']:.4f}", f"{op['accuracy']:.4f}",
                        c["TP"], c["FP"], c["TN"], c["FN"]])
        print(f"Appended results to {args.results_csv}")


def predict(args):
    """Classify your own patch images. They should look like PCam patches:
    96x96 px H&E tiles at the same magnification (level 2 of Camelyon16)."""
    from PIL import Image

    device = get_device()
    model, saved_thr, img_size, arch = load_model(args.model)
    model.to(device, memory_format=torch.channels_last)  # faster convs with mixed precision
    thr = saved_thr if args.threshold is None else args.threshold
    tf = eval_transform()
    print(f"Model: {arch} ({args.model})")

    if os.path.isdir(args.path):
        files = sorted(os.path.join(args.path, f) for f in os.listdir(args.path)
                       if f.lower().endswith(IMAGE_EXTS))
    else:
        files = [args.path]

    rows = []
    with torch.no_grad():
        for f in files:
            img = Image.open(f).convert("RGB")
            x = gpu_preprocess(tf(img).unsqueeze(0), img_size, device)
            p = torch.sigmoid(model(x)).item()
            label = int(p >= thr)
            rows.append((f, p, label))
            print(f"{f}: {LABEL_NAMES[label]:<14} P(metastasis)={p:.4f}  (threshold {thr:.4f})")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "prob_metastasis", "predicted_label", "threshold"])
            for f, p, label in rows:
                w.writerow([f, f"{p:.6f}", label, f"{thr:.6f}"])
        print(f"Wrote {len(rows)} predictions to {args.csv}")


def build_feature_extractor(model_path=None, arch="resnet50"):
    """Feature vector per patch (512-dim for resnet18/34, 2048 for resnet50),
    for clustering, similarity search or slide-level models.
    Uses your fine-tuned checkpoint if given, else ImageNet weights for `arch`."""
    if model_path:
        model = load_model(model_path)[0]
    else:
        constructor, weights_enum = ARCHS[arch]
        model = constructor(weights=weights_enum.DEFAULT)
    model.fc = nn.Identity()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ResNet-18/34/50 metastasis detector for PCam")
    sub = ap.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download PCam (about 7.5 GB) with torchvision")
    d.add_argument("--root", default="data")
    d.add_argument("--keep-gz", action="store_true",
                   help="keep the .gz archives after unzipping (default: delete them)")

    t = sub.add_parser("train", help="train on the PCam train split, validate on valid")
    t.add_argument("--arch", default="resnet50", choices=list(ARCHS))
    t.add_argument("--root", default="data")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="adamw",
                   help="sgd (plain), adam, or adamw (Adam with decoupled weight decay)")
    t.add_argument("--weight-decay", type=float, default=None,
                   help="default: 1e-4 for adamw, 0 for adam and sgd")
    t.add_argument("--momentum", type=float, default=0.0,
                   help="SGD momentum (default 0 = plain SGD)")
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--img-size", type=int, default=224, help="224 (accurate) or 96 (fast)")
    t.add_argument("--unfreeze", action="store_true", help="fine-tune the whole network")
    t.add_argument("--resume", default=None,
                   help="start from the weights of an earlier checkpoint (e.g. stage 1 -> stage 2)")
    t.add_argument("--restart", action="store_true",
                   help="ignore an existing <out>_last.pth and start this run over")
    t.add_argument("--out", default=None, help="default: pcam_<arch>.pth")
    t.add_argument("--target-sensitivity", type=float, default=0.95)
    t.add_argument("--select-by", default="auc", choices=list(SELECT_HIGHER_IS_BETTER),
                   help="validation metric used to pick the best epoch (default: auc)")
    t.add_argument("--max-train", type=int, default=None, help="use a random subset of N train patches")
    t.add_argument("--max-val", type=int, default=None, help="use a random subset of N val patches")
    t.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help="data-loading processes (default: number of CPU cores, up to 8)")
    t.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("test", help="evaluate a checkpoint on the PCam test split")
    e.add_argument("--root", default="data")
    e.add_argument("--model", default="pcam_resnet50.pth")
    e.add_argument("--threshold", type=float, default=None, help="override the saved threshold")
    e.add_argument("--batch-size", type=int, default=256)
    e.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    e.add_argument("--results-csv", default=None,
                   help="append this model's test metrics as a row to a CSV")

    sub.add_parser("archs", help="list the available ResNet architectures")

    p = sub.add_parser("predict", help="classify your own patch image(s)")
    p.add_argument("path", help="an image file or a folder of images")
    p.add_argument("--model", default="pcam_resnet50.pth")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--csv", default=None)

    args = ap.parse_args()
    if args.command == "download":
        download_pcam(args.root, args.keep_gz)
    elif args.command == "train":
        train(args)
    elif args.command == "test":
        test(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "archs":
        list_archs()


if __name__ == "__main__":
    main()
