"""Builds notebooks/02_baselines_E1_E2.ipynb."""
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 02 · Baselines: E1 (CNN from scratch) and E2 (transfer learning)
**CS 466 Term Project – From Lab to Field**

Question: *how large is the lab-to-field gap?* All models here are trained **only on PlantVillage (lab)**. Model selection (early stopping) also uses only the lab validation split, so PlantDoc stays completely unseen until the final evaluation.

| ID | Model | Training | Course link |
|---|---|---|---|
| E1 | Small CNN, 4 conv blocks, trained from scratch | 30 epochs max, Adam 1e-3 | Week 3 (CNNs) |
| E2a | EfficientNet-B0, ImageNet weights | head 5 epochs (backbone frozen), then fine-tune blocks 6–7 with lr/10 | Week 4 (architectures), Week 6 (transfer learning) |
| E2b | ResNet50, ImageNet weights | same, fine-tune stage conv5 | Week 4 (residual connections), Week 6 |

**Test sets:** lab = PlantVillage test (2,755 images); field = PlantDoc test (236); field-all = every usable PlantDoc image (2,528), a larger and more stable estimate that is valid only while the model has never seen PlantDoc (E1–E4).

**Runtime:** about 20–30 min on a Colab T4 GPU (*Runtime → Change runtime type → T4 GPU*). On a CPU it takes a few hours."""),
md("## 1. Setup"),
code("""import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
QUICK = os.environ.get("CS466_QUICK") == "1"     # smoke test: tiny data, 1 epoch per stage

if IN_COLAB:
    os.environ["CS466_DATA_DIR"] = "/content/data"       # fast local disk
    os.environ["CS466_MODELS_DIR"] = "/content/models"   # no Google Drive needed
    if not os.path.exists("/content/Plant-Disease-CS466"):
        from getpass import getpass
        token = getpass("GitHub token (read access to the private repo): ")  # not stored anywhere
        subprocess.run(["git", "clone", "-q",
                        f"https://{token}@github.com/TolTen/Plant-Disease-CS466.git",
                        "/content/Plant-Disease-CS466"], check=True)
    os.chdir("/content/Plant-Disease-CS466")
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

from src import config as C, data as D, models as M, train as T
from src import prepare_data
if not C.SPLITS_CSV.exists():
    prepare_data.main()          # ~3 min on Colab: same images as everyone else (splits/splits.csv.gz)
HAS_GPU = T.setup_runtime()
if not HAS_GPU and not QUICK:
    print("WARNING: no GPU - full training will take hours. On Colab choose a T4 GPU runtime.")"""),
md("## 2. Data"),
code("""df = D.load_splits()
train_rows = D.select(df, "pv", "train")
val_rows = D.select(df, "pv", "val")
test_sets = {
    "lab": D.select(df, "pv", "test"),
    "field": D.select(df, "pd", "test"),
    "field_all": df[(df.domain == "pd") & df.split.isin(["test", "val", "pool"])].reset_index(drop=True),
}
if QUICK:   # a few images per class, only to check that the whole notebook runs
    small = lambda r, n: r.groupby("y", group_keys=False).head(n).reset_index(drop=True)
    train_rows, val_rows = small(train_rows, 8), small(val_rows, 2)
    test_sets = {k: small(v, 2) for k, v in test_sets.items()}

BATCH = 16 if QUICK else 64
train_ds = D.make_dataset(train_rows, training=True, batch_size=BATCH)
val_ds = D.make_dataset(val_rows, training=False, batch_size=BATCH)
cw = D.class_weights(train_rows)       # PlantVillage is capped at 550/class, but 7 classes have fewer
print({k: len(v) for k, v in [("train", train_rows), ("val", val_rows)] + list(test_sets.items())})"""),
code("""E1_EPOCHS, HEAD_EPOCHS, FT_EPOCHS = (1, 1, 1) if QUICK else (30, 5, 15)
histories, rows = {}, []

def finish(exp, model, hist, notes=""):
    \"\"\"Evaluate on all test sets, log to results/results.csv, save predictions and weights.\"\"\"
    metrics, preds = T.evaluate(model, test_sets, batch_size=BATCH)
    rows.append(T.log_result(exp, model, hist, metrics, notes))
    T.save_preds(exp, test_sets, preds)
    if not QUICK:
        T.save_weights(model, exp)
    histories[exp] = hist
    print({k: round(v, 3) for k, v in metrics.items()})"""),
md("## 3. E1 – small CNN trained from scratch\nLower bound: no pretrained features, so everything must be learned from 9.6k lab images."),
code("""cnn = M.small_cnn()
print("parameters:", f"{cnn.count_params():,}")
hist = T.fit(cnn, train_ds, val_ds, E1_EPOCHS, lr=1e-3, class_weight=cw, patience=5, stage="scratch")
hist.insert(0, "epoch", range(1, len(hist) + 1))
finish("E1_small_cnn", cnn, hist)"""),
md("## 4. E2a – EfficientNet-B0 (transfer learning)"),
code("""effnet, hist = T.train_transfer("efficientnet_b0", train_ds, val_ds, cw, HEAD_EPOCHS, FT_EPOCHS)
finish("E2_efficientnet_b0", effnet, hist)"""),
md("## 5. E2b – ResNet50 (transfer learning)"),
code("""resnet, hist = T.train_transfer("resnet50", train_ds, val_ds, cw, HEAD_EPOCHS, FT_EPOCHS)
finish("E2_resnet50", resnet, hist)"""),
md("## 6. Results\n`gap_acc` = lab accuracy − field accuracy (percentage points / 100). Macro-F1 weights every class equally, which matters because PlantDoc classes are imbalanced."),
code("""import pandas as pd
res = pd.DataFrame(rows).set_index("exp")
cols = ["params_total", "epochs", "sec_per_epoch", "lab_acc", "lab_f1", "field_acc", "field_f1",
        "field_all_acc", "field_all_f1", "gap_acc"]
res[cols]"""),
md("### Training curves (epoch comparison)\nValidation accuracy on the lab split per epoch. For E2 the dashed line marks where fine-tuning starts (backbone partly unfrozen, lr ÷ 10)."),
code("""import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
C.FIG_DIR.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
ft_start = None
for exp, h in histories.items():
    name = res.loc[exp, "model"]
    for ax, key in zip(axes, ["val_accuracy", "val_loss"]):
        ax.plot(h.epoch, h[key], color=C.MODEL_COLORS[name], lw=2, label=C.MODEL_LABELS[name])
    if (h.stage == "finetune").any():
        ft_start = h[h.stage == "finetune"].epoch.iloc[0] - 0.5   # same for both E2 models
for ax in axes:
    if ft_start:
        ax.axvline(ft_start, color="#666666", ls="--", lw=1)
    ax.set_xlabel("epoch")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(color="#e5e5e5"); ax.set_axisbelow(True)
if ft_start:
    axes[0].text(ft_start + 0.2, 0.05, "E2: fine-tuning starts (lr ÷ 10)", fontsize=8, color="#444444")
axes[0].set_ylabel("validation accuracy (lab)"); axes[1].set_ylabel("validation loss (lab)")
axes[0].legend(frameon=False, loc="center right")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "fig_e1e2_curves.png", dpi=200, bbox_inches="tight")
plt.show()"""),
md("### Lab vs. field accuracy"),
code("""fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(res))
bl = ax.bar(x - 0.2, res.lab_acc * 100, 0.38, color=C.COLOR_LAB, label="lab (PlantVillage test)")
bf = ax.bar(x + 0.2, res.field_acc * 100, 0.38, color=C.COLOR_FIELD, label="field (PlantDoc test)")
for bars in (bl, bf):
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
ax.set_xticks(x, [C.MODEL_LABELS[m] for m in res.model])
ax.set_ylabel("accuracy (%)"); ax.set_ylim(0, 105)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig(C.FIG_DIR / "fig_e1e2_lab_vs_field.png", dpi=200, bbox_inches="tight")
plt.show()"""),
md("### Which field classes fail? (best E2 model)\nPer-class accuracy on PlantDoc (field-all, 2.5k images, more stable than the 236-image test split)."),
code("""best = res[res.index.str.startswith("E2")].field_all_acc.idxmax()
p = pd.read_csv(C.RESULTS_DIR / f"preds_{best}.csv")
fa = p[p.set == "field_all"]
per_class = fa.assign(ok=fa.y == fa.pred).groupby("label").ok.mean().sort_values()
lab = p[p.set == "lab"]
lab_pc = lab.assign(ok=lab.y == lab.pred).groupby("label").ok.mean()
table = pd.DataFrame({"field_acc": per_class, "lab_acc": lab_pc[per_class.index]}).round(3)
table.to_csv(C.RESULTS_DIR / f"per_class_{best}.csv")
print("best E2 model:", best)
table"""),
code("""from sklearn.metrics import confusion_matrix
cm = confusion_matrix(fa.y, fa.pred, labels=range(C.NUM_CLASSES), normalize="true")
fig, ax = plt.subplots(figsize=(8.5, 7.5))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
names = [n.replace("_", " ") for n in C.CLASS_NAMES]
ax.set_xticks(range(C.NUM_CLASSES), names, rotation=90, fontsize=7)
ax.set_yticks(range(C.NUM_CLASSES), names, fontsize=7)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
fig.colorbar(im, ax=ax, fraction=0.04, label="share of true class")
plt.tight_layout()
plt.savefig(C.FIG_DIR / f"fig_confusion_field_{best}.png", dpi=200)
plt.show()

# the most common wrong predictions (true -> predicted)
wrong = fa[fa.y != fa.pred].groupby(["label", fa.pred.map(lambda i: C.CLASS_NAMES[i])]).size()
wrong.sort_values(ascending=False).head(10)"""),
md("""## 7. Observations
*(to be written after the full run – numbers come from the tables above)*"""),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"gpuType": "T4"}
for i, c in enumerate(nb.cells):
    c["id"] = f"nb02-{i:02d}"
nbf.write(nb, "notebooks/02_baselines_E1_E2.ipynb")
print("written")
