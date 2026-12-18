"""
Class activation mapping (CAM) for the fine-tuned PCam ResNet models
====================================================================

Shows which regions of a histopathology patch drove the model's metastasis
prediction, using CAM (Zhou et al., "Learning Deep Features for
Discriminative Localization", CVPR 2016).

How it works: the ResNet ends in  last conv block (layer4) -> global average
pooling -> one linear layer (Dropout, a no-op at test time, then
Linear(512, 1) for ResNet-34). The CAM is the layer4 feature maps weighted by
that linear layer's weights and summed:
    CAM(x, y) = sum_k  w_k * A_k(x, y)
Because of the average pooling, the model's metastasis score is exactly the
average of this map (plus the bias), so the map shows how much each location
contributed to the score. Positive = evidence FOR metastasis, negative =
evidence AGAINST. No gradients are needed.

PCam's label depends only on the CENTRE 32x32 px of each 96x96 patch. The
figures draw that region as a dashed box, so you can check whether the
model looks where the label is defined.

Requires pcam_resnet_baseline_selection.py in the same folder (it reuses
the model and data code), plus matplotlib.

USAGE (Colab, after the usual setup: Drive mounted, data in data/pcam/)
-----
    # 2 examples of each outcome (TP, FP, FN, TN) from the test split
    python pcam_cam.py --model /content/drive/MyDrive/pcam_runs/pcam_resnet34_full.pth \
        --root data/ --per-group 2 --out /content/drive/MyDrive/pcam_runs/cam

    # Specific test-split patches by index
    python pcam_cam.py --model ... --root data/ --indices 12 345 6789 --out ...

    # Your own patch images (96x96 H&E tiles)
    python pcam_cam.py --model ... --images patch1.png patch2.png --out ...

OPTIONS
-------
    --per-group N     examples per outcome: TP, FP, FN, TN (default 2)
    --pick            confident (default): the model's most confident example
                      of each outcome, e.g. the false alarm it was surest
                      about. random: random examples of each outcome.
    --min-tissue F    only pick patches that are at least F tissue (e.g. 0.9),
                      skipping empty glass and fat
    --match-appearance only pick patches of similar brightness and nucleus density
                      (middle 50% of tissue-rich patches), so all examples look
                      like comparable tissue. Best combined with --pick random.
    --groups N        N groups of 4 look-alike patches, each with one TP, FP, FN and
                      TN for this model (similar brightness, nucleus density, stain
                      colour, saturation). Rows: G1 TP FP FN TN, G2 TP FP FN TN, ...
                      groups.csv lists the groups.
    --pairs N         matched groups instead of TP/FP/FN/TN: N metastasis-labelled
                      patches at random, each paired with the most similar-looking
                      normal patch (brightness, nucleus density, stain colour,
                      saturation). Rows: M1..MN then N1..NN; pairs.csv lists the pairs.
    --match-colour    only pick patches with similar stain colour (pink vs purple)
                      and colour strength (middle 50% of tissue-rich patches)
    --threshold       cutoff for TP/FP/FN/TN (default 0.5; "saved" = the
                      checkpoint's 95%-sensitivity threshold)
    --target          metastasis (default) or normal (shows the map flipped)
    --method          cam (default) or gradcam, for comparison. Grad-CAM also
                      allows --layer layer3 (a finer 14x14 map)
    --seed            for --pick random

The heatmap panel shows the CAM scaled to 0..1 (Zhou et al.'s convention).
An extra "signed" panel shows the raw map: orange = for metastasis, purple =
against, centred on zero.

OUTPUT
------
    cam_grid.png        one row per patch: original | CAM | overlay | signed CAM
    cam_<n>_<...>.png   one figure per patch
    cam_summary.csv     patch, outcome, label, P(metastasis), and how much of the
                        heatmap falls inside the centre 32x32 region

    *** For research use only. CAM shows where the model looked; it does not
    *** prove the model reasons the way a pathologist does.
"""

import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn

from pcam_resnet_baseline_selection import (
    PCamH5, collect_logits, eval_transform, get_device, gpu_preprocess,
    load_model, make_loader,
)

OUTCOMES = ["TP", "FP", "FN", "TN"]
OUTCOME_TEXT = {
    "TP": "true positive (metastasis, detected)",
    "FP": "false positive (normal, flagged)",
    "FN": "false negative (metastasis, missed)",
    "TN": "true negative (normal, cleared)",
}
CENTRE = (32, 64)  # centre 32x32 region of a 96x96 PCam patch: pixels 32..63


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
class CAM:
    """Original CAM: final-layer feature maps weighted by the linear layer's weights."""

    def __init__(self, model):
        self.model = model
        self.activations = None
        model.layer4.register_forward_hook(self._save)
        linear = model.fc[-1] if isinstance(model.fc, nn.Sequential) else model.fc
        self.weight = linear.weight.detach()[0]        # [C] metastasis weights
        self.bias = float(linear.bias.detach()[0])
        self.max_check_error = 0.0                     # |mean(CAM) + bias - logit|

    def _save(self, module, inputs, output):
        self.activations = output.detach()

    @torch.no_grad()
    def __call__(self, x, target="metastasis"):
        """Returns (signed CAM [h, w], P(metastasis))."""
        logit = self.model(x).squeeze()
        A = self.activations[0].float()                                  # [C, h, w]
        cam = torch.einsum("c,chw->hw", self.weight.float().to(A.device), A)
        # Sanity check: with global average pooling, mean(CAM) + bias == the logit.
        err = abs(cam.mean().item() + self.bias - logit.item())
        self.max_check_error = max(self.max_check_error, err)
        if target == "normal":
            cam = -cam
        return cam.cpu().numpy(), torch.sigmoid(logit).item()


class GradCAM:
    def __init__(self, model, layer_name="layer4"):
        self.model = model
        self.layer = getattr(model, layer_name)
        self.activations = None
        self.gradients = None
        self.layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, x, target="metastasis"):
        """x: preprocessed batch [1, 3, H, W]. Returns (cam [h, w] in 0..1, P(metastasis))."""
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()                 # single metastasis logit
        score = logit if target == "metastasis" else -logit
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # [1, C, 1, 1]
        cam = torch.relu((weights * self.activations).sum(dim=1))[0]     # [h, w]
        return cam.detach().float().cpu().numpy(), torch.sigmoid(logit).item()


def upsample(cam, size=96):
    """Bilinear upsampling of the raw (signed) map to patch size."""
    t = torch.from_numpy(np.ascontiguousarray(cam))[None, None]
    return nn.functional.interpolate(t, size=(size, size), mode="bilinear",
                                     align_corners=False)[0, 0].numpy()


def scale01(cam):
    """Min-max scale to 0..1, as in Zhou et al. (2016)."""
    lo, hi = cam.min(), cam.max()
    return (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)


def centre_fraction(cam96):
    """Share of the total heatmap mass inside the centre 32x32 region
    (that region is 1/9 = 11% of the patch area)."""
    a, b = CENTRE
    total = cam96.sum()
    return float(cam96[a:b, a:b].sum() / total) if total > 0 else float("nan")


# ---------------------------------------------------------------------------
# Choosing patches
# ---------------------------------------------------------------------------
def outcome_of(label, pred):
    if label == 1:
        return "TP" if pred == 1 else "FN"
    return "FP" if pred == 1 else "TN"


def appearance_stats(x_path, chunk=2048):
    """Per-patch appearance measures, read straight from the PCam .h5 file:
      tissue     fraction of pixels that are tissue (coloured or dark), not glass/fat
      brightness mean grey level (0-255)
      dark       fraction of very dark pixels, a rough proxy for nucleus density
      pinkness   mean (red - blue) over tissue pixels: higher = pinker (more eosin),
                 lower = bluer/purpler (more haematoxylin) -> the patch's stain colour
      sat        mean colour saturation over tissue pixels (pale vs vivid staining)
    """
    import h5py
    x = h5py.File(x_path, "r")["x"]
    tissue, bright, dark, pink, satur = [], [], [], [], []
    for s in range(0, len(x), chunk):
        a = x[s:s + chunk].astype(np.float32)                 # [n, 96, 96, 3]
        grey = a.mean(-1)
        mx, mn = a.max(-1), a.min(-1)
        sat = (mx - mn) / (mx + 1e-6)
        tis = (sat > 0.08) | (grey < 180)
        n_t = np.maximum(tis.sum((1, 2)), 1)
        tissue.append(tis.mean((1, 2)))
        bright.append(grey.mean((1, 2)))
        dark.append((grey < 110).mean((1, 2)))
        pink.append(((a[..., 0] - a[..., 2]) * tis).sum((1, 2)) / n_t)
        satur.append((sat * tis).sum((1, 2)) / n_t)
    return (np.concatenate(tissue), np.concatenate(bright), np.concatenate(dark),
            np.concatenate(pink), np.concatenate(satur))


def comparable_pool(x_path, min_tissue, match_appearance, match_colour=False):
    """Indices of patches allowed as examples: tissue-rich and, if requested, with
    brightness and nucleus density inside the middle half (25th-75th percentile)
    of the tissue-rich patches, so all examples look like similar tissue."""
    tissue, bright, dark, pink, satur = appearance_stats(x_path)
    keep = tissue >= min_tissue
    print(f"  tissue filter (>= {min_tissue:.0%} tissue): {keep.sum()} of {len(keep)} test patches")
    if match_appearance and keep.any():
        b_lo, b_hi = np.percentile(bright[keep], [25, 75])
        d_lo, d_hi = np.percentile(dark[keep], [25, 75])
        keep &= (bright >= b_lo) & (bright <= b_hi) & (dark >= d_lo) & (dark <= d_hi)
        print(f"  appearance match (brightness {b_lo:.0f}-{b_hi:.0f}, dark-pixel share "
              f"{d_lo:.2f}-{d_hi:.2f}): {keep.sum()} patches left")
    if match_colour and keep.any():
        ref = tissue >= min_tissue
        p_lo, p_hi = np.percentile(pink[ref], [25, 75])
        s_lo, s_hi = np.percentile(satur[ref], [25, 75])
        keep &= (pink >= p_lo) & (pink <= p_hi) & (satur >= s_lo) & (satur <= s_hi)
        print(f"  colour match (pink-vs-blue {p_lo:.0f}-{p_hi:.0f}, saturation "
              f"{s_lo:.2f}-{s_hi:.2f}): {keep.sum()} patches left")
    return keep, tissue


def choose_matched_pairs(root, n_pairs, min_tissue, match_colour, seed, out_dir):
    """Matched groups: n_pairs metastasis-labelled patches chosen at random, each paired
    with the most similar-looking normal-labelled patch. Similarity = distance between
    standardised appearance measures (brightness, dark-pixel share = nucleus density,
    pink-vs-blue stain colour, saturation). Chosen by LABEL, not by any model, so every
    model is compared on the same two groups. Order: M1..Mn, then N1..Nn (Nk matches Mk)."""
    ds = PCamH5(root, "test", eval_transform())
    print("Measuring appearance of the test patches...", flush=True)
    tissue, bright, dark, pink, satur = appearance_stats(ds.x_path)
    y = np.asarray(ds.targets)
    pool = tissue >= min_tissue
    feats = np.stack([bright, dark, pink, satur], axis=1)
    z = (feats - feats[pool].mean(0)) / (feats[pool].std(0) + 1e-9)
    pos_ok = pool & (y == 1)
    if match_colour:
        p_lo, p_hi = np.percentile(pink[pool], [25, 75])
        s_lo, s_hi = np.percentile(satur[pool], [25, 75])
        pos_ok &= (pink >= p_lo) & (pink <= p_hi) & (satur >= s_lo) & (satur <= s_hi)
    pos, neg = np.where(pos_ok)[0], np.where(pool & (y == 0))[0]
    print(f"  candidates: {len(pos)} metastasis, {len(neg)} normal patches")
    if len(pos) < n_pairs:
        raise SystemExit("Not enough metastasis patches; lower --min-tissue or drop --match-colour")
    rng = np.random.default_rng(seed)
    used, pairs = set(), []
    for i in rng.choice(pos, n_pairs, replace=False):
        d = np.linalg.norm(z[neg] - z[i], axis=1)
        for j in np.argsort(d):
            if neg[j] not in used:
                used.add(neg[j]); pairs.append((int(i), int(neg[j]), float(d[j]))); break
    with open(os.path.join(out_dir, "pairs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "metastasis_patch", "normal_lookalike_patch", "appearance_distance"])
        for k, (i, j, dist) in enumerate(pairs, 1):
            w.writerow([k, f"test#{i}", f"test#{j}", f"{dist:.3f}"])
    print("  matched pairs (metastasis -> most similar normal; distance, lower = more alike):")
    for k, (i, j, dist) in enumerate(pairs, 1):
        print(f"    M{k} test#{i:<6} <-> N{k} test#{j:<6} distance {dist:.2f}")
    chosen = [(i, None) for i, _, _ in pairs] + [(j, None) for _, j, _ in pairs]
    return ds, chosen


def choose_similar_groups(model, img_size, root, threshold, n_groups, min_tissue, match_colour,
                          seed, device, out_dir, n_candidates=400):
    """Groups of 4 look-alike patches, one per outcome (TP, FP, FN, TN) for THIS model.
    Appearance = standardised brightness, dark-pixel share (nucleus density), pink-vs-blue
    stain colour and saturation. For many random anchors from the rarest outcome, the
    nearest patch of each other outcome is found; the tightest groups win. Groups share
    no patches and are kept visually distinct from each other. Rows: G1 TP FP FN TN, G2 ..."""
    ds = PCamH5(root, "test", eval_transform())
    print(f"Scoring all {len(ds)} test patches...", flush=True)
    logits, labels = collect_logits(model, make_loader(ds, 256, False, 2), device, img_size)
    probs = torch.sigmoid(logits).numpy()
    labels = labels.numpy()
    outcome = np.array([outcome_of(int(y), int(p >= threshold)) for y, p in zip(labels, probs)])

    print("Measuring appearance of the test patches...", flush=True)
    tissue, bright, dark, pink, satur = appearance_stats(ds.x_path)
    pool = tissue >= min_tissue
    if match_colour:
        p_lo, p_hi = np.percentile(pink[pool], [25, 75])
        s_lo, s_hi = np.percentile(satur[pool], [25, 75])
        pool &= (pink >= p_lo) & (pink <= p_hi) & (satur >= s_lo) & (satur <= s_hi)
    feats = np.stack([bright, dark, pink, satur], axis=1)
    z = (feats - feats[pool].mean(0)) / (feats[pool].std(0) + 1e-9)

    idx = {o: np.where(pool & (outcome == o))[0] for o in OUTCOMES}
    for o in OUTCOMES:
        print(f"  {o}: {len(idx[o])} candidate patches")
        if len(idx[o]) < n_groups:
            raise SystemExit(f"Too few {o} patches; lower --min-tissue or drop --match-colour")
    rarest = min(OUTCOMES, key=lambda o: len(idx[o]))
    rng = np.random.default_rng(seed)
    anchors = rng.choice(idx[rarest], min(n_candidates, len(idx[rarest])), replace=False)

    cands = []
    for a in anchors:
        group = {rarest: int(a)}
        for o in OUTCOMES:
            if o != rarest:
                d = np.linalg.norm(z[idx[o]] - z[a], axis=1)
                group[o] = int(idx[o][np.argmin(d)])
        members = [group[o] for o in OUTCOMES]
        centre = z[members].mean(0)
        spread = float(np.linalg.norm(z[members] - centre, axis=1).mean())
        cands.append((spread, group, centre))
    cands.sort(key=lambda c: c[0])

    chosen_groups, used = [], set()
    for min_sep in (1.0, 0.5, 0.0):                  # prefer visually distinct groups
        for spread, group, centre in cands:
            if len(chosen_groups) == n_groups:
                break
            members = set(group.values())
            if members & used:
                continue
            if any(np.linalg.norm(centre - c) < min_sep for _, _, c in chosen_groups):
                continue
            chosen_groups.append((spread, group, centre)); used |= members
        if len(chosen_groups) == n_groups:
            break

    with open(os.path.join(out_dir, "groups.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "outcome", "patch", "prob_metastasis", "group_spread"])
        for g, (spread, group, _) in enumerate(chosen_groups, 1):
            for o in OUTCOMES:
                w.writerow([g, o, f"test#{group[o]}", f"{probs[group[o]]:.4f}", f"{spread:.3f}"])
    print("  look-alike groups (spread: lower = more alike):")
    for g, (spread, group, _) in enumerate(chosen_groups, 1):
        print(f"    G{g} spread {spread:.2f}: " + "  ".join(f"{o} test#{group[o]}" for o in OUTCOMES))
    chosen = [(group[o], o) for _, group, _ in chosen_groups for o in OUTCOMES]
    return ds, chosen


def choose_test_patches(model, img_size, root, threshold, per_group, pick, seed, device,
                        min_tissue=0.0, match_appearance=False, match_colour=False):
    ds = PCamH5(root, "test", eval_transform())
    allowed = None
    if min_tissue > 0 or match_appearance or match_colour:
        print("Measuring tissue content of the test patches...", flush=True)
        allowed, _ = comparable_pool(ds.x_path, min_tissue, match_appearance, match_colour)
    print(f"Scoring all {len(ds)} test patches to find examples...", flush=True)
    logits, labels = collect_logits(model, make_loader(ds, 256, False, 2), device, img_size)
    probs = torch.sigmoid(logits).numpy()
    labels = labels.numpy()
    preds = (probs >= threshold).astype(int)

    groups = {o: [] for o in OUTCOMES}
    for i, (y, p) in enumerate(zip(labels, preds)):
        if allowed is None or allowed[i]:
            groups[outcome_of(int(y), int(p))].append(i)

    chosen = []
    rng = random.Random(seed)
    for o in OUTCOMES:
        idx = groups[o]
        print(f"  {o}: {len(idx)} patches")
        if not idx:
            continue
        if pick == "random":
            sel = rng.sample(idx, min(per_group, len(idx)))
        else:
            # most confident: highest P for predicted-positive, lowest for predicted-negative
            key = (lambda i: -probs[i]) if o in ("TP", "FP") else (lambda i: probs[i])
            sel = sorted(idx, key=key)[:per_group]
        chosen += [(i, o) for i in sel]
    return ds, chosen


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def draw_centre_box(ax):
    from matplotlib.patches import Rectangle
    a, b = CENTRE
    ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False,
                           ec="white", lw=1.4, ls=(0, (4, 3))))


def plot_row(axes, img96, cam01, signed96, title, method_name):
    axes[0].imshow(img96)
    axes[0].set_title(title, fontsize=9, loc="left")
    axes[1].imshow(cam01, cmap="inferno", vmin=0, vmax=1)
    axes[1].set_title(method_name + " (scaled 0-1)", fontsize=9)
    axes[2].imshow(img96)
    axes[2].imshow(cam01, cmap="inferno", alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title("overlay", fontsize=9)
    m = float(np.abs(signed96).max()) or 1.0
    axes[3].imshow(signed96, cmap="PuOr_r", vmin=-m, vmax=m)
    axes[3].set_title("signed: orange for, purple against", fontsize=9)
    for ax in axes:
        draw_centre_box(ax)
        ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description="CAM for PCam ResNet checkpoints")
    ap.add_argument("--model", required=True, help="e.g. pcam_resnet34_full.pth")
    ap.add_argument("--root", default="data", help="PCam data folder (for test-split examples)")
    ap.add_argument("--out", default="cam")
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--pick", choices=["confident", "random"], default="confident")
    ap.add_argument("--threshold", default="0.5", help='a number, or "saved"')
    ap.add_argument("--method", choices=["cam", "gradcam"], default="cam")
    ap.add_argument("--layer", choices=["layer3", "layer4"], default="layer4",
                    help="Grad-CAM only; CAM always uses layer4")
    ap.add_argument("--target", choices=["metastasis", "normal"], default="metastasis")
    ap.add_argument("--indices", type=int, nargs="*", help="specific test-split indices")
    ap.add_argument("--images", nargs="*", help="your own image files instead of PCam")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-tissue", type=float, default=0.0,
                    help="only use patches with at least this fraction of tissue, e.g. 0.9 "
                         "(skips empty glass and fat)")
    ap.add_argument("--match-appearance", action="store_true",
                    help="only use patches of similar brightness and nucleus density, so the "
                         "examples look like comparable tissue")
    ap.add_argument("--groups", type=int, default=0,
                    help="N groups of 4 look-alike patches, one TP, FP, FN and TN each "
                         "(outcomes of this model)")
    ap.add_argument("--pairs", type=int, default=0,
                    help="matched groups: N metastasis patches + their N most similar-looking "
                         "normal patches (chosen by label, not by the model)")
    ap.add_argument("--match-colour", action="store_true",
                    help="only use patches with similar H&E stain colour (pink vs purple) "
                         "and colour strength")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    model, saved_thr, img_size, arch = load_model(args.model)
    model.to(device).eval()
    threshold = saved_thr if args.threshold == "saved" else float(args.threshold)
    if args.method == "cam" and args.layer != "layer4":
        raise SystemExit("CAM is defined on the last conv block only (layer4); "
                         "use --method gradcam for layer3")
    method_name = "CAM" if args.method == "cam" else "Grad-CAM"
    print(f"Method: {method_name} | model: {arch} | input {img_size}px | layer {args.layer} "
          f"| target {args.target} | threshold {threshold:.4f}")

    # (uint8 tensor [3,96,96], label or None, outcome or "", name)
    items = []
    tf = eval_transform()
    if args.images:
        for f in args.images:
            items.append((tf(Image.open(f).convert("RGB")), None, "", os.path.basename(f)))
    else:
        if args.indices:
            ds = PCamH5(args.root, "test", tf)
            chosen = [(i, None) for i in args.indices]
        elif args.groups:
            ds, chosen = choose_similar_groups(model, img_size, args.root, threshold, args.groups,
                                               args.min_tissue, args.match_colour, args.seed,
                                               device, args.out)
        elif args.pairs:
            ds, chosen = choose_matched_pairs(args.root, args.pairs, args.min_tissue,
                                              args.match_colour, args.seed, args.out)
        else:
            ds, chosen = choose_test_patches(model, img_size, args.root, threshold,
                                             args.per_group, args.pick, args.seed, device,
                                             args.min_tissue, args.match_appearance,
                                             args.match_colour)
        for i, o in chosen:
            x, y = ds[i]
            items.append((x, int(y), o, f"test#{i}"))

    if args.method == "cam":
        cam_engine = CAM(model)
    else:
        for p in model.parameters():
            p.requires_grad_(True)  # gradients must flow to the hooked layer
        cam_engine = GradCAM(model, args.layer)
    rows = []
    for k, (x, y, o, name) in enumerate(items):
        inp = gpu_preprocess(x.unsqueeze(0), img_size, device)
        cam, prob = cam_engine(inp, args.target)          # full precision (no autocast)
        signed96 = upsample(cam, 96)
        cam96 = scale01(signed96)
        pred = int(prob >= threshold)
        if y is not None and not o:
            o = outcome_of(y, pred)
        rows.append({"name": name, "outcome": o, "label": "" if y is None else y,
                     "prob_metastasis": prob, "pred": pred,
                     "centre_fraction": centre_fraction(cam96),
                     "img": x.permute(1, 2, 0).numpy(), "cam": cam96, "signed": signed96})

    # Individual figures
    for k, r in enumerate(rows):
        fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.2), dpi=150)
        label_txt = "" if r["label"] == "" else f" | label {'metastasis' if r['label'] else 'normal'}"
        title = f"{r['name']}  {OUTCOME_TEXT.get(r['outcome'], '')}\nP(metastasis) = {r['prob_metastasis']:.3f}{label_txt}"
        plot_row(axes, r["img"], r["cam"], r["signed"], title, method_name)
        fig.tight_layout()
        safe = r["name"].replace("#", "").replace(".", "_")
        fig.savefig(os.path.join(args.out, f"{args.method}_{k:02d}_{r['outcome'] or 'img'}_{safe}.png"),
                    facecolor="white")
        plt.close(fig)

    # Grid of all patches
    n = len(rows)
    if n:
        fig, axes = plt.subplots(n, 4, figsize=(10, 2.5 * n), dpi=150, squeeze=False)
        for k, r in enumerate(rows):
            title = f"{r['outcome'] or r['name']}  P={r['prob_metastasis']:.3f}  ({r['name']})"
            plot_row(axes[k], r["img"], r["cam"], r["signed"], title, method_name)
        fig.suptitle(f"{method_name}, {arch} ({args.layer}, evidence for {args.target}); "
                     f"dashed box = centre 32x32 px that defines the label", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(os.path.join(args.out, f"{args.method}_grid.png"), facecolor="white")
        plt.close(fig)

    with open(os.path.join(args.out, f"{args.method}_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patch", "outcome", "label", "prob_metastasis", "predicted", "threshold",
                    "cam_fraction_in_centre"])
        for r in rows:
            w.writerow([r["name"], r["outcome"], r["label"], f"{r['prob_metastasis']:.4f}",
                        r["pred"], f"{threshold:.4f}", f"{r['centre_fraction']:.3f}"])

    print(f"\nSaved {n} {method_name} figures + {args.method}_grid.png + "
          f"{args.method}_summary.csv to {args.out}")
    print("cam_fraction_in_centre: share of the heatmap inside the centre region "
          "(0.11 = no preference for the centre, since it is 1/9 of the patch)")
    for r in rows:
        print(f"  {r['name']:<12} {r['outcome'] or '-':<3} P={r['prob_metastasis']:.3f}  "
              f"centre share={r['centre_fraction']:.2f}")
    if args.method == "cam":
        e = cam_engine.max_check_error
        print(f"\nCAM check, mean(CAM) + bias vs model logit: max difference {e:.2e} "
              f"({'OK' if e < 1e-2 else 'UNEXPECTED, please report'})")


if __name__ == "__main__":
    main()
