"""
Shapley values for 16x16 sub-patches of PCam patches
====================================================

Measures how much each 16x16 sub-patch of a 96x96 PCam patch pushed a
trained ResNet towards "metastasis" or towards "normal", using Shapley values
from cooperative game theory (Shapley 1953; as used for model explanation by
Lundberg & Lee, NeurIPS 2017).

Players and game
----------------
  * players: the 36 sub-patches of a 6x6 grid (16x16 px each; --tile 16)
  * value of a set S of sub-patches: the model's metastasis score (logit) when
    only the sub-patches in S are shown and every other sub-patch is replaced
    by a "removed" version (default: a heavily blurred copy of the patch,
    which keeps the stain colour but removes cell detail)
  * Shapley value of a sub-patch: its average marginal contribution
    v(S + tile) - v(S), averaged over all orders in which sub-patches can be
    added. Positive = pushes towards metastasis, negative = towards normal.
    Colours match the signed CAM: orange = towards metastasis, purple = towards normal.

Exact Shapley values need 2^36 model evaluations, so they are ESTIMATED by
sampling random orderings (permutation sampling, Strumbelj & Kononenko 2014),
with antithetic (reversed) pairs to reduce noise. Each patch uses
(--permutations) x 37 model evaluations; the standard error of every
estimate is reported.

Built-in checks
---------------
  * efficiency: the Shapley values of a patch add up exactly to
    v(all sub-patches) - v(none), i.e. the full-patch score minus the
    all-removed score
  * the full-patch score matches the model's normal prediction on that patch

PCam's label is defined by the centre 32x32 px, which is exactly the 2x2
block of the four central sub-patches; the figures outline it, and the
summary reports how much of the total Shapley magnitude falls in those four
tiles (4/36 = 0.11 means no special focus on the centre).

Requires pcam_resnet_baseline_selection.py and pcam_cam.py in the same folder.

USAGE (Colab, data in data/pcam/)
-----
    # same patches as your CAM figures (recommended, for comparison)
    python pcam_shapley.py --model /content/drive/MyDrive/pcam_runs/pcam_resnet34_adam_full.pth \\
        --root data/ --indices 1 2 3 4 5 6 7 8 \\
        --out /content/drive/MyDrive/pcam_runs/shapley_adam

    # or let it pick 2 confident examples of each outcome (TP, FP, FN, TN)
    python pcam_shapley.py --model ... --root data/ --per-group 2 --out ...

OPTIONS
-------
    --permutations N  sampled orderings per patch (default 256; more = less noise)
    --baseline        blur (default), mean (patch's average colour) or gray
    --tile            sub-patch size in px; must divide 96 (default 16 -> 6x6 grid)
    --threshold       cutoff for TP/FP/FN/TN labels (default 0.5)
    --batch-size      model evaluations per GPU batch (default 256)

OUTPUT
------
    shapley_grid.png           all patches: original | Shapley map | overlay
    shapley_<n>_<...>.png      one figure per patch, with values in each tile
    shapley_values.csv         every patch x tile: Shapley value and its std. error
    shapley_summary.csv        per patch: outcome, P, full and removed scores,
                               sum of Shapley values, centre share, max std. error

    *** For research use only. Shapley values describe this model's behaviour
    *** under this removal scheme; they are not a pathology assessment.
"""

import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn

from pcam_cam import OUTCOME_TEXT, choose_test_patches, draw_centre_box, outcome_of
from pcam_resnet_baseline_selection import (
    MEAN, STD, PCamH5, autocast_for, eval_transform, get_device, gpu_preprocess, load_model,
)

PATCH = 96


# ---------------------------------------------------------------------------
# Value function: model score with some sub-patches removed
# ---------------------------------------------------------------------------
class MaskedScorer:
    def __init__(self, model, img_size, device, tile):
        self.model, self.img_size, self.device, self.tile = model, img_size, device, tile
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def prep(self, x01):
        """float batch in 0..1 at 96 px -> model input (same steps as gpu_preprocess)."""
        if self.img_size != PATCH:
            x01 = nn.functional.interpolate(x01, size=(self.img_size, self.img_size),
                                            mode="bilinear", align_corners=False)
        return ((x01 - self.mean) / self.std).contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def scores(self, full01, removed01, tile_masks, batch_size):
        """tile_masks: bool [N, g, g] (True = sub-patch shown). Returns logits [N]."""
        out = []
        for s in range(0, len(tile_masks), batch_size):
            m = tile_masks[s:s + batch_size].float()
            m = m.repeat_interleave(self.tile, 1).repeat_interleave(self.tile, 2)[:, None]  # [b,1,96,96]
            x = m * full01 + (1 - m) * removed01
            with autocast_for(self.device):
                logits = self.model(self.prep(x)).squeeze(1)
            out.append(logits.float())
        return torch.cat(out)


def make_removed(full01, kind):
    """The 'removed' version of a patch that hidden sub-patches are replaced with."""
    if kind == "blur":
        from torchvision.transforms.functional import gaussian_blur
        return gaussian_blur(full01, kernel_size=[31, 31], sigma=[10.0, 10.0])
    if kind == "mean":
        return full01.mean(dim=(2, 3), keepdim=True).expand_as(full01).clone()
    return torch.full_like(full01, 0.5)  # gray


def shapley_permutation(scorer, full01, removed01, grid, n_perm, batch_size, seed):
    """Monte-Carlo Shapley values with antithetic permutation pairs.
    Returns (phi [n], std_error [n], v_full, v_empty)."""
    n = grid * grid
    g = torch.Generator().manual_seed(seed)
    half = max(1, n_perm // 2)
    perms = [torch.randperm(n, generator=g) for _ in range(half)]
    perms = perms + [p.flip(0) for p in perms]                     # antithetic pairs

    steps = torch.arange(n + 1)
    contrib = torch.zeros(len(perms), n)
    v_full = v_empty = None
    for start in range(0, len(perms), max(1, batch_size // (n + 1))):
        chunk = perms[start:start + max(1, batch_size // (n + 1))]
        masks = []
        for p in chunk:
            rank = torch.empty(n, dtype=torch.long)
            rank[p] = torch.arange(n)
            masks.append((rank[None, :] < steps[:, None]).view(n + 1, grid, grid))  # prefixes 0..n
        values = scorer.scores(full01, removed01, torch.cat(masks).to(scorer.device),
                               batch_size).cpu().view(len(chunk), n + 1)
        for j, p in enumerate(chunk):
            contrib[start + j, p] = values[j, 1:] - values[j, :-1]
        if v_full is None:
            v_empty, v_full = values[0, 0].item(), values[0, -1].item()

    # average each antithetic pair first, so the standard error uses independent units
    pair = (contrib[:half] + contrib[half:2 * half]) / 2 if len(perms) > 1 else contrib
    phi = pair.mean(0)
    se = pair.std(0, unbiased=True) / np.sqrt(len(pair)) if len(pair) > 1 else torch.zeros(n)
    return phi.numpy(), se.numpy(), v_full, v_empty


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_patch(axes, img96, phi_grid, tile, title, annotate):
    import matplotlib.pyplot as plt  # noqa: F401
    from matplotlib.patches import Rectangle
    m = float(np.abs(phi_grid).max()) or 1.0
    up = np.kron(phi_grid, np.ones((tile, tile)))
    axes[0].imshow(img96)
    axes[0].set_title(title, fontsize=9, loc="left")
    axes[1].imshow(up, cmap="PuOr_r", vmin=-m, vmax=m)
    axes[1].set_title("Shapley value per sub-patch", fontsize=9)
    axes[2].imshow(img96)
    axes[2].imshow(up, cmap="PuOr_r", vmin=-m, vmax=m, alpha=0.55)
    axes[2].set_title("overlay", fontsize=9)
    g = phi_grid.shape[0]
    for ax in axes[1:]:
        for k in range(1, g):  # tile grid lines
            ax.axhline(k * tile - 0.5, color="white", lw=0.4, alpha=0.6)
            ax.axvline(k * tile - 0.5, color="white", lw=0.4, alpha=0.6)
    if annotate:
        for r in range(g):
            for c in range(g):
                v = phi_grid[r, c]
                axes[1].text(c * tile + tile / 2 - 0.5, r * tile + tile / 2 - 0.5, f"{v:+.2f}",
                             ha="center", va="center", fontsize=5.5,
                             color="white" if abs(v) > 0.55 * m else "#1a1a1a")
    for ax in axes:
        draw_centre_box(ax)
        ax.set_xticks([]); ax.set_yticks([])
    return m


def main():
    ap = argparse.ArgumentParser(description="Shapley values for PCam sub-patches")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="shapley")
    ap.add_argument("--indices", type=int, nargs="*", help="specific test-split indices")
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--pick", choices=["confident", "random"], default="confident")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--permutations", type=int, default=256)
    ap.add_argument("--baseline", choices=["blur", "mean", "gray"], default="blur")
    ap.add_argument("--tile", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if PATCH % args.tile:
        raise SystemExit(f"--tile must divide {PATCH}")
    grid = PATCH // args.tile

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    model, _, img_size, arch = load_model(args.model)
    model.to(device).eval()
    print(f"Model: {arch} @ {img_size}px | {grid}x{grid} sub-patches of {args.tile}px | "
          f"{args.permutations} permutations | removed = {args.baseline}")

    tf = eval_transform()
    if args.indices:
        ds = PCamH5(args.root, "test", tf)
        chosen = [(i, None) for i in args.indices]
    else:
        ds, chosen = choose_test_patches(model, img_size, args.root, args.threshold,
                                         args.per_group, args.pick, args.seed, device)

    scorer = MaskedScorer(model, img_size, device, args.tile)
    centre_tiles = np.zeros((grid, grid), bool)
    a, b = 32 // args.tile, 64 // args.tile
    centre_tiles[a:b, a:b] = True

    rows, value_rows = [], []
    for k, (i, outcome) in enumerate(chosen):
        x, y = ds[i]
        full01 = x.unsqueeze(0).to(device).float() / 255
        removed01 = make_removed(full01, args.baseline)
        phi, se, v_full, v_empty = shapley_permutation(scorer, full01, removed01, grid,
                                                       args.permutations, args.batch_size,
                                                       args.seed + i)
        with torch.no_grad(), autocast_for(device):
            ref_logit = model(gpu_preprocess(x.unsqueeze(0), img_size, device)).float().item()
        prob = float(torch.sigmoid(torch.tensor(v_full)))
        pred = int(prob >= args.threshold)
        outcome = outcome or outcome_of(int(y), pred)
        phi_grid = phi.reshape(grid, grid)
        mag = np.abs(phi_grid)
        centre_share = float(mag[centre_tiles].sum() / mag.sum()) if mag.sum() > 0 else float("nan")
        r = {"k": k, "name": f"test#{i}", "label": int(y), "outcome": outcome, "prob": prob,
             "v_full": v_full, "v_empty": v_empty, "sum_phi": float(phi.sum()),
             "ref_logit": ref_logit, "centre_share": centre_share, "max_se": float(se.max()),
             "phi_grid": phi_grid, "img": x.permute(1, 2, 0).numpy()}
        rows.append(r)
        for t in range(grid * grid):
            value_rows.append([r["name"], t // grid, t % grid, f"{phi[t]:.5f}", f"{se[t]:.5f}",
                               int(centre_tiles.flat[t])])
        print(f"  {r['name']:<12} {outcome:<3} P={prob:.3f}  sum(phi)={r['sum_phi']:+.3f} "
              f"= {v_full:+.3f} - ({v_empty:+.3f})  centre share={centre_share:.2f}  "
              f"max s.e.={r['max_se']:.3f}", flush=True)

        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), dpi=170)
        title = (f"{r['name']}  {OUTCOME_TEXT.get(outcome, outcome)}\n"
                 f"P(metastasis)={prob:.3f} | label {'metastasis' if y else 'normal'}")
        m = plot_patch(axes, r["img"], phi_grid, args.tile, title, annotate=True)
        sm = plt.cm.ScalarMappable(cmap="PuOr_r", norm=plt.Normalize(-m, m))
        cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
        cb.set_label("towards normal  <-  Shapley value (logit)  ->  towards metastasis", fontsize=7)
        fig.savefig(os.path.join(args.out, f"shapley_{k:02d}_{outcome}_{i}.png"),
                    facecolor="white", bbox_inches="tight")
        plt.close(fig)

    # grid of all patches
    if rows:
        n = len(rows)
        fig, axes = plt.subplots(n, 3, figsize=(7.8, 2.6 * n), dpi=150, squeeze=False)
        for k, r in enumerate(rows):
            plot_patch(axes[k], r["img"], r["phi_grid"], args.tile,
                       f"{r['outcome']}  P={r['prob']:.3f}  ({r['name']})", annotate=False)
        fig.suptitle(f"Shapley values, {arch}: orange = towards metastasis, purple = towards normal "
                     f"({args.tile}px sub-patches; dashed box = label region)", fontsize=9.5)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(os.path.join(args.out, "shapley_grid.png"), facecolor="white")
        plt.close(fig)

    with open(os.path.join(args.out, "shapley_values.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patch", "tile_row", "tile_col", "shapley_value", "std_error", "in_centre"])
        w.writerows(value_rows)
    with open(os.path.join(args.out, "shapley_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patch", "label", "outcome", "prob_metastasis", "score_full", "score_removed",
                    "sum_shapley", "centre_share", "max_std_error"])
        for r in rows:
            w.writerow([r["name"], r["label"], r["outcome"], f"{r['prob']:.4f}", f"{r['v_full']:.4f}",
                        f"{r['v_empty']:.4f}", f"{r['sum_phi']:.4f}", f"{r['centre_share']:.3f}",
                        f"{r['max_se']:.4f}"])

    eff = max(abs(r["sum_phi"] - (r["v_full"] - r["v_empty"])) for r in rows) if rows else 0
    ref = max(abs(r["v_full"] - r["ref_logit"]) for r in rows) if rows else 0
    print(f"\nChecks: sum of Shapley values vs score(full) - score(removed): max diff {eff:.1e} "
          f"({'OK' if eff < 1e-3 else 'UNEXPECTED'}); full-patch score vs normal prediction: "
          f"max diff {ref:.1e} ({'OK' if ref < 0.05 else 'UNEXPECTED'})")
    print(f"Saved shapley_grid.png, per-patch figures, shapley_values.csv and "
          f"shapley_summary.csv to {args.out}")
    print("centre share: share of total |Shapley| in the 4 central sub-patches (0.11 = no focus).")


if __name__ == "__main__":
    main()
