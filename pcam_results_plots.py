"""
pcam_results_plots.py - every results figure for the PCam ResNet project, from your own logs.

Makes:
  1. sgd_test_metrics.png               test accuracy / NLL / AUC of the SGD baselines (ResNet-18/34/50)
  2. sgd_validation_over_training.png   validation accuracy / NLL / AUC after every epoch, SGD baselines
  3. resnet34_sgd_vs_adam_over_training.png   the same for ResNet-34, SGD vs Adam
  4. resnet34_sgd_vs_adam_best.png      saved (best-epoch) models side by side: validation, and test if available
  5. confusion_test_sgd.png             confusion matrices with TPR / FNR / FPR / TNR, SGD baselines, test set
  6. confusion_test_resnet34_sgd_vs_adam.png  the same for ResNet-34 SGD vs Adam, test set
  7. confusion_test_all_models.png      all four models side by side, test set
     (6 and 7 need the Adam model's row in the CSV: run the `test` command on it first)
  Optional, with --validation-confusion: confusion_val_resnet34_sgd_vs_adam.png (validation set).
  + all_results.pdf with every figure, one per page.

Inputs (all written by pcam_resnet_baseline_selection.py / run_pcam_baselines.sh):
  --sgd-log   runner log of the SGD baselines   (e.g. sgd.log)
  --adam-log  runner log of the Adam run        (e.g. adam.log)
  --csv       test results CSV from the `test` command (--results-csv), e.g. comparison_sgd.csv

Usage (Colab):
  python pcam_results_plots.py \
      --sgd-log  /content/drive/MyDrive/pcam_runs/sgd.log \
      --adam-log /content/drive/MyDrive/pcam_runs/adam.log \
      --csv      /content/drive/MyDrive/pcam_runs/comparison_sgd.csv \
      --out      /content/drive/MyDrive/pcam_runs/figures

All confusion matrices use the TEST split by default. Each model's threshold was chosen on the
validation split to give 95% sensitivity there; the test matrices show how it holds up on new data.
"""
import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

# ----------------------------------------------------------------------------- style
NAVY, TEAL, GRAY = "#0c447c", "#1d9e75", "#9c9c9c"      # Adam / SGD / other models
INK, INK2, GRID = "#1a1a1a", "#666666", "#e7e7e7"
MODEL_COLOR = {"resnet18": TEAL, "resnet34": NAVY, "resnet50": GRAY}
MODEL_MARK = {"resnet18": "o", "resnet34": "s", "resnet50": "^"}
ARCHS = ["resnet18", "resnet34", "resnet50"]
CM_CMAP = LinearSegmentedColormap.from_list("seq", ["#f2f5fa", "#9db4d6", "#1f3f73"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#c2c2c2",
                     "xtick.color": INK2, "ytick.color": INK2})

METRICS = [  # (key in history tuple, title, format, higher_is_better)
    ("acc", "Accuracy (%)", "{:.2f}%", True),
    ("nll", "NLL (lower is better)", "{:.3f}", False),
    ("auc", "AUC", "{:.4f}", True),
]


def pretty(arch):
    return arch.replace("resnet", "ResNet-")


# ----------------------------------------------------------------------------- parsing
EPOCH_RE = re.compile(r"Epoch (\d+)/\d+\s+train_loss=([\d.]+)\s+val_acc=([\d.]+)%\s+"
                      r"val_NLL=([\d.]+)\s+val_AUC=([\d.]+)")
STAGE_RE = re.compile(r"===.*\s(resnet\d+) stage (\d)")
BEST_RE = re.compile(r"Best model \(epoch (\d+)")
CONF_RE = re.compile(r"confusion\s+TP=(\d+) FP=(\d+) TN=(\d+) FN=(\d+)")


def read_log(path):
    """Return {arch: {"history": {(stage, epoch): dict}, "best_epoch": int, "confusion": dict}}.

    Only the final stage-2 "Best model" block counts as the saved model. Resumed runs work:
    epochs logged before an interruption are kept, and later lines overwrite earlier ones.
    """
    runs, arch, stage, pending_best = {}, None, None, None
    for line in open(path, errors="replace"):
        m = STAGE_RE.search(line)
        if m:
            arch, stage = m.group(1), int(m.group(2))
            runs.setdefault(arch, {"history": {}})
            continue
        if arch is None:
            continue
        m = EPOCH_RE.search(line)
        if m:
            ep, loss, acc, nll, auc = m.groups()
            runs[arch]["history"][(stage, int(ep))] = {
                "loss": float(loss), "acc": float(acc), "nll": float(nll), "auc": float(auc)}
            continue
        m = BEST_RE.search(line)
        if m:
            pending_best = int(m.group(1))
            continue
        m = CONF_RE.search(line)
        if m and stage == 2 and pending_best is not None:
            tp, fp, tn, fn = map(int, m.groups())
            runs[arch]["best_epoch"] = pending_best
            runs[arch]["confusion"] = {"TP": tp, "FP": fp, "TN": tn, "FN": fn}
            pending_best = None
    return runs


def read_test_csv(path):
    """Return {(arch, optimizer): row}; the optimizer comes from the checkpoint name (_sgd / _adam).
    If a model was tested twice, the last row wins."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        name = os.path.basename(r["checkpoint"]).lower()
        opt = "adam" if "adam" in name else "sgd" if "sgd" in name else "other"
        out[(r["arch"], opt)] = {
            "acc": float(r["accuracy"]) * 100, "nll": float(r["nll"]), "auc": float(r["auc"]),
            "TP": int(r["TP"]), "FP": int(r["FP"]), "TN": int(r["TN"]), "FN": int(r["FN"])}
    return out


# ----------------------------------------------------------------------------- helpers
def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, zorder=0)


def dot_panel(ax, labels, values, colors, title, fmt, higher_better, mark_best=True):
    """One metric, one dot per model, value written next to it; best value in bold.
    Dots, not bars: AUC/NLL differences are small and bars would have to start at 0."""
    ys = list(range(len(labels)))[::-1]
    best = (max if higher_better else min)(range(len(values)), key=lambda i: values[i])
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.6 or abs(hi) * 0.01
    ax.set_xlim(lo - pad, hi + pad * 1.6)
    for y, v, c, i in zip(ys, values, colors, range(len(values))):
        ax.hlines(y, lo - pad, v, color=GRID, lw=1.2, zorder=1)
        ax.scatter(v, y, s=110, color=c, edgecolor="white", lw=1.5, zorder=3)
        ax.text(v + pad * 0.12, y, fmt.format(v) + ("  (best)" if mark_best and i == best else ""), va="center",
                fontsize=9.5, color=INK, weight="bold" if mark_best and i == best else "normal")
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.xaxis.set_major_locator(MaxNLocator(4))


def best_combined_epoch(hist):
    """Stage-2 epoch with the best equal-weight mean rank of validation accuracy, NLL and AUC
    (rank 1 = best; higher accuracy/AUC and lower NLL are better). Ties go to the higher AUC."""
    eps = sorted(e for (st, e) in hist if st == 2)
    if not eps:
        return None

    def rank(e, k, higher_better):
        v = hist[(2, e)][k]
        return 1 + sum((hist[(2, o)][k] > v) if higher_better else (hist[(2, o)][k] < v) for o in eps)

    mean_rank = {e: sum(rank(e, k, hb) for k, _t, _f, hb in METRICS) / 3 for e in eps}
    return min(eps, key=lambda e: (mean_rank[e], -hist[(2, e)]["auc"]))


def history_figure(series, title, xlabel):
    """series: list of (label, history, color, marker, linewidth, saved_epoch).

    A star marks the epoch with the best combination of validation accuracy, NLL and AUC.
    If the saved checkpoint (chosen by validation AUC during training) is a different epoch,
    it is marked with an open circle: that is the model the test results come from."""
    steps = [(1, 1)] + [(2, e) for e in range(1, 9)]
    xlabels = ["head\nonly"] + [f"FT {e}" for e in range(1, 9)]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), dpi=200)
    differs = []
    for label, hist, color, marker, lw, saved_ep in series:
        xs = [i for i, s in enumerate(steps) if s in hist]
        comb_ep = best_combined_epoch(hist)
        if saved_ep and comb_ep and saved_ep != comb_ep:
            differs.append(f"{label.split(' (')[0]}: best combination FT {comb_ep}, saved FT {saved_ep}")
        for ax, (k, *_rest) in zip(axes, METRICS):
            ax.plot(xs, [hist[steps[i]][k] for i in xs], color=color, marker=marker, lw=lw, ms=6,
                    label=label, zorder=3)
            if comb_ep:
                ax.scatter(steps.index((2, comb_ep)), hist[(2, comb_ep)][k], marker="*", s=330,
                           color=color, edgecolor="white", lw=1.2, zorder=5)
            if saved_ep and saved_ep != comb_ep and (2, saved_ep) in hist:
                ax.scatter(steps.index((2, saved_ep)), hist[(2, saved_ep)][k], s=190, facecolor="none",
                           edgecolor=color, lw=2, zorder=4)
    for ax, (k, t, fmt, _) in zip(axes, METRICS):
        ax.set_xticks(range(len(steps)), xlabels, fontsize=9)
        ax.set_title("Validation " + (t if t.startswith(("NLL", "AUC")) else t[0].lower() + t[1:]),
                     loc="left", fontsize=12, color=INK, pad=10)
        ax.set_xlabel(xlabel, color=INK2)
        ax.margins(y=0.08)
        clean(ax)
    axes[0].legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    note = ("★ = epoch with the best combination of validation accuracy, NLL and AUC "
            "(equal-weight mean rank).")
    if differs:
        note += ("   ○ = saved checkpoint (best validation AUC), used for the test results: "
                 + "; ".join(differs) + ".")
    else:
        note += "   It is also the saved checkpoint (best validation AUC) used for the test results."
    fig.text(0.01, 0.015, note, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    return fig


def confusion_panel(ax, title, c):
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    cells = [[("TP", tp), ("FN", fn)], [("FP", fp), ("TN", tn)]]   # rows = actual, cols = predicted
    totals = [tp + fn, fp + tn]
    pct = [[n / totals[r] * 100 for _, n in cells[r]] for r in range(2)]
    ax.imshow(pct, cmap=CM_CMAP, vmin=0, vmax=100)
    for r in range(2):
        for col in range(2):
            name, n = cells[r][col]
            p = pct[r][col]
            ink = "white" if p > 55 else INK
            ax.text(col, r - 0.13, f"{name}R {p:.1f}%", ha="center", va="center", fontsize=15,
                    weight="bold", color=ink)
            ax.text(col, r + 0.17, f"{name} = {n:,}", ha="center", va="center", fontsize=10.5, color=ink)
    ax.set_xticks([0, 1], ["Metastasis", "Normal"])
    ax.set_yticks([0, 1], [f"Metastasis\n(n={totals[0]:,})", f"Normal\n(n={totals[1]:,})"])
    ax.set_xlabel("Predicted", color=INK2)
    ax.set_ylabel("Actual", color=INK2)
    acc = (tp + tn) / (tp + fp + tn + fn) * 100
    ax.set_title(f"{title}\naccuracy at threshold {acc:.2f}%", fontsize=12, pad=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0)


CM_NOTE = ("TPR = TP/(TP+FN) (sensitivity)   FNR = FN/(TP+FN) (miss rate)   "
           "FPR = FP/(FP+TN) (false-alarm rate)   TNR = TN/(FP+TN) (specificity)\n"
           "Rates are per actual class, so each row sums to 100%. "
           "All at the 95%-sensitivity threshold chosen on the validation set.")


def confusion_figure(title, items):
    fig, axes = plt.subplots(1, len(items), figsize=(4.3 * len(items), 5.2), dpi=200)
    axes = [axes] if len(items) == 1 else axes
    for ax, (t, c) in zip(axes, items):
        confusion_panel(ax, t, c)
    fig.suptitle(title, fontsize=14, weight="bold", y=0.99)
    fig.text(0.5, 0.015, CM_NOTE, ha="center", fontsize=8.5 if len(items) > 2 else 7.5, color=INK2)
    fig.tight_layout(rect=[0, 0.10, 1, 0.95])
    return fig


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sgd-log", required=True, help="runner log of the SGD baselines")
    p.add_argument("--adam-log", help="runner log of the Adam run (optional)")
    p.add_argument("--csv", help="test results CSV from the `test` command (optional)")
    p.add_argument("--adam-arch", default="resnet34", help="architecture optimised with Adam")
    p.add_argument("--out", default="figures", help="output folder")
    p.add_argument("--validation-confusion", action="store_true",
                   help="also draw validation-set confusion matrices (by default only the test split is used)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sgd = read_log(a.sgd_log)
    adam = read_log(a.adam_log) if a.adam_log else {}
    test = read_test_csv(a.csv)
    arch_a = a.adam_arch
    archs = [x for x in ARCHS if x in sgd]
    figs = []

    def save(fig, name):
        fig.savefig(os.path.join(a.out, name), facecolor="white")
        figs.append(fig)
        print("wrote", os.path.join(a.out, name))

    # 1. SGD test metrics
    sgd_test = [x for x in archs if (x, "sgd") in test]
    if sgd_test:
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), dpi=200)
        for ax, (k, t, fmt, hb) in zip(axes, METRICS):
            dot_panel(ax, [pretty(x) for x in sgd_test], [test[(x, "sgd")][k] for x in sgd_test],
                      [MODEL_COLOR[x] for x in sgd_test], "Test " + (t if t.startswith(("NLL", "AUC")) else t[0].lower() + t[1:]), fmt, hb)
        fig.suptitle("SGD baselines on the PCam test split (32,768 patches)", x=0.01, ha="left",
                     fontsize=13, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save(fig, "sgd_test_metrics.png")
    else:
        print("no SGD rows in the test CSV: skipping sgd_test_metrics.png")

    # 2. SGD validation over training
    series = [(pretty(x) + (" (chosen baseline)" if x == arch_a else ""), sgd[x]["history"],
               MODEL_COLOR[x], MODEL_MARK[x], 2.8 if x == arch_a else 1.8, sgd[x].get("best_epoch"))
              for x in archs]
    save(history_figure(series, "SGD baselines: validation metrics after each epoch", "Model version during SGD training"),
         "sgd_validation_over_training.png")

    have_adam = arch_a in adam and arch_a in sgd
    if have_adam:
        # 3. SGD vs Adam over training
        series = [("SGD baseline", sgd[arch_a]["history"], TEAL, "o", 2.2, sgd[arch_a].get("best_epoch")),
                  ("Adam", adam[arch_a]["history"], NAVY, "s", 2.6, adam[arch_a].get("best_epoch"))]
        save(history_figure(series, f"{pretty(arch_a)}: SGD baseline vs Adam, validation metrics after each "
                            "epoch", "Model version during training"),
             f"{arch_a}_sgd_vs_adam_over_training.png")

        # 4. SGD vs Adam, saved models
        rows = []
        for opt, run in (("SGD", sgd[arch_a]), ("Adam", adam[arch_a])):
            ep = run.get("best_epoch")
            if ep and (2, ep) in run["history"]:
                rows.append((f"{opt} (val, epoch {ep})", run["history"][(2, ep)], TEAL if opt == "SGD" else NAVY))
        for opt, key, color in (("SGD", "sgd", TEAL), ("Adam", "adam", NAVY)):
            if (arch_a, key) in test:
                rows.append((f"{opt} (test)", test[(arch_a, key)], color))
        fig, axes = plt.subplots(1, 3, figsize=(15, 1.2 + 0.75 * len(rows)), dpi=200)
        for ax, (k, t, fmt, hb) in zip(axes, METRICS):
            dot_panel(ax, [r[0] for r in rows], [r[1][k] for r in rows], [r[2] for r in rows], t, fmt, hb,
                      mark_best=False)   # val and test are not comparable with each other
        note = "" if (arch_a, "adam") in test else "   (Adam test result not in the CSV yet)"
        fig.suptitle(f"{pretty(arch_a)}: SGD baseline vs Adam, saved models{note}", x=0.01, ha="left",
                     fontsize=13, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        save(fig, f"{arch_a}_sgd_vs_adam_best.png")
    else:
        print(f"no Adam run for {arch_a} in the logs: skipping the SGD vs Adam figures")

    # 5-7. confusion matrices: TEST split (the threshold of each model was set on validation)
    if sgd_test:
        save(confusion_figure("Test set: SGD baselines (32,768 patches)",
                              [(f"{pretty(x)} (SGD)", test[(x, 'sgd')]) for x in sgd_test]),
             "confusion_test_sgd.png")
    if (arch_a, "sgd") in test and (arch_a, "adam") in test:
        save(confusion_figure(f"Test set: {pretty(arch_a)}, SGD vs Adam",
                              [("SGD", test[(arch_a, "sgd")]), ("Adam", test[(arch_a, "adam")])]),
             f"confusion_test_{arch_a}_sgd_vs_adam.png")
        save(confusion_figure("Test set: all models (32,768 patches)",
                              [(f"{pretty(x)} (SGD)", test[(x, 'sgd')]) for x in sgd_test]
                              + [(f"{pretty(arch_a)} (Adam)", test[(arch_a, "adam")])]),
             "confusion_test_all_models.png")
    else:
        print(f"Adam test row for {arch_a} not in the CSV: skipping the test-set SGD vs Adam confusion "
              f"matrices (run the `test` command on the Adam model first)")

    # optional: validation-set matrices (what model selection saw; sensitivity is 95% by construction)
    if a.validation_confusion and have_adam and "confusion" in sgd[arch_a] and "confusion" in adam[arch_a]:
        save(confusion_figure(f"Validation set: {pretty(arch_a)}, SGD vs Adam (saved models)",
                              [(f"SGD (epoch {sgd[arch_a]['best_epoch']})", sgd[arch_a]["confusion"]),
                               (f"Adam (epoch {adam[arch_a]['best_epoch']})", adam[arch_a]["confusion"])]),
             f"confusion_val_{arch_a}_sgd_vs_adam.png")

    with PdfPages(os.path.join(a.out, "all_results.pdf")) as pdf:
        for f in figs:
            pdf.savefig(f, facecolor="white")
    print("wrote", os.path.join(a.out, "all_results.pdf"))


if __name__ == "__main__":
    main()
