"""Builds notebooks/01_data_preparation.ipynb (kept as a script so the notebook is reproducible)."""
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# 01 · Data preparation
**CS 466 Term Project – From Lab to Field: Transfer Learning for Robust Plant Disease Classification**

This notebook downloads both datasets, maps the classes they share, builds the train / validation / test splits and saves the figures used in the *Data* section of the report.

| Dataset | Role | Images used |
|---|---|---|
| PlantVillage [Hughes & Salathé 2015] | **lab**: one leaf, plain background, uniform light | up to 550 per class, split 70/10/20 |
| PlantDoc [Singh et al. 2020] | **field**: real photos, cluttered backgrounds | all images of the 27 shared classes |

Runs on CPU in about 3 minutes (most of it is downloading, ~1.2 GB). The exact images of every split are fixed in `splits/splits.csv.gz`, so every team member and every Colab session uses the same data."""),
md("## 1. Setup\nWorks both locally (run from the repo) and on Google Colab. On Colab the data goes to the fast local disk (`/content/data`, ~3 min per session)."),
code("""import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules

if IN_COLAB:
    os.environ["CS466_DATA_DIR"] = "/content/data"   # local disk: much faster than Google Drive
    if not os.path.exists("/content/Plant-Disease-CS466"):
        from getpass import getpass
        token = getpass("GitHub token (read access to the private repo): ")  # not stored anywhere
        subprocess.run(["git", "clone", "-q",
                        f"https://{token}@github.com/TolTen/Plant-Disease-CS466.git",
                        "/content/Plant-Disease-CS466"], check=True)
    os.chdir("/content/Plant-Disease-CS466")
else:
    # local run: move from notebooks/ to the repo root so `src` can be imported
    if os.path.basename(os.getcwd()) == "notebooks":
        os.chdir("..")
sys.path.insert(0, os.getcwd())

from src import config as C
print("repo:", C.ROOT, "| data:", C.DATA_DIR)"""),
md("## 2. Download and build the splits\n`src/prepare_data.py` does the work; finished steps are skipped on re-runs. Two details matter for a fair evaluation:\n- **Windows-safe reading:** 87 PlantDoc file names contain characters Windows does not allow, so images are read straight from git and saved under new names.\n- **No train/test leakage:** PlantDoc train images that are (near-)duplicates of a test image are removed (difference hash), as are duplicates inside the train split."),
code("""from src import prepare_data
if not C.SPLITS_CSV.exists():
    prepare_data.main()

import pandas as pd
df = pd.read_csv(C.SPLITS_CSV)
print(len(df), "rows in", C.SPLITS_CSV.name)"""),
md("## 3. Class mapping\n27 of the 28 PlantDoc classes also exist in PlantVillage. *Tomato two-spotted spider mites* is dropped (PlantDoc has 2 train and 0 test images)."),
code("""mapping = pd.DataFrame(C.CLASSES, columns=["label", "PlantVillage folder", "PlantDoc folder"])
C.RESULTS_DIR.mkdir(exist_ok=True)
mapping.to_csv(C.RESULTS_DIR / "class_mapping.csv", index=False)
mapping"""),
md("## 4. Split sizes\n- **pv**: lab images, train / val / test.\n- **pv_seg**: segmented (black background) twins of the pv train images, used for background randomization (E4).\n- **pd**: field images. `test` = official PlantDoc test split (never trained on); `val` = 15% of PlantDoc train (early stopping in E5); `pool` = the rest, used in nested 10 / 25 / 50 / 100% subsets for few-shot fine-tuning (E5)."),
code("""summary = df.groupby(["domain", "split"]).size().rename("images").reset_index()
summary.to_csv(C.RESULTS_DIR / "data_summary.csv", index=False)
print(summary.to_string(index=False))

pool = df[(df.domain == "pd") & (df.split == "pool")]
print("\\nE5 few-shot subset sizes (cumulative):")
for f in C.FEWSHOT_FRACS:
    print(f"  {int(f*100):>3}% -> {(pool.fewshot_frac <= f).sum()} images")"""),
md("## 5. Figure: images per class\nThe lab set has 3–10× more images per class than the field set, and field classes are imbalanced (37–150 pool images). This is why we report **macro-F1** next to accuracy."),
code("""import matplotlib.pyplot as plt
import numpy as np
C.FIG_DIR.mkdir(exist_ok=True)

lab = df[df.domain == "pv"].groupby("label").size()
field = df[(df.domain == "pd") & df.split.isin(["pool", "val", "test"])].groupby("label").size()
order = lab.add(field, fill_value=0).sort_values().index
y = np.arange(len(order))

fig, ax = plt.subplots(figsize=(7.5, 8))
ax.barh(y + 0.2, lab[order], height=0.38, color=C.COLOR_LAB, label="PlantVillage (lab)")
ax.barh(y - 0.2, field[order], height=0.38, color=C.COLOR_FIELD, label="PlantDoc (field)")
ax.set_yticks(y, [o.replace("_", " ") for o in order], fontsize=8)
ax.set_xlabel("images used")
ax.legend(loc="lower right", frameon=False)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(C.FIG_DIR / "fig_class_counts.png", dpi=200)
plt.show()"""),
md("## 6. Figure: lab vs. field examples\nSame class, three versions: PlantVillage photo, its segmented twin (used in E4) and a PlantDoc field photo. The gap is visible: plain grey backgrounds and single centred leaves in the lab, clutter, several leaves, hands and shadows in the field."),
code("""%config InlineBackend.figure_formats = ["jpeg"]   # photo grid as JPEG keeps the notebook small
from PIL import Image
show = ["apple_scab", "corn_common_rust", "grape_black_rot", "potato_late_blight", "tomato_septoria", "squash_powdery_mildew"]
rng = np.random.default_rng(C.SEED)
fig, axes = plt.subplots(3, len(show), figsize=(2.1 * len(show), 6.6))
for j, label in enumerate(show):
    pv = df[(df.domain == "pv") & (df.split == "train") & (df.label == label)].sample(1, random_state=C.SEED).iloc[0]
    seg_path = pv.path.replace("pv/", "pv_seg/", 1)
    pdr = df[(df.domain == "pd") & (df.split == "test") & (df.label == label)].sample(1, random_state=C.SEED).iloc[0]
    for i, p in enumerate([pv.path, seg_path, pdr.path]):
        axes[i, j].imshow(Image.open(C.PROC_DIR / p)); axes[i, j].axis("off")
    axes[0, j].set_title(label.replace("_", " "), fontsize=9)
for i, name in enumerate(["PlantVillage\\n(lab)", "segmented\\n(for E4)", "PlantDoc\\n(field)"]):
    axes[i, 0].text(-0.08, 0.5, name, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(C.FIG_DIR / "fig_lab_vs_field.jpg", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 90})
plt.show()"""),
md("""## 7. Summary (for the *Data* section of the report)
- **27 shared classes**; PlantVillage: 13,771 lab images (9,639 / 1,377 / 2,755), plus 9,639 segmented twins.
- PlantDoc: 236 field test images, 344 validation, 1,948 in the few-shot pool.
- 15 PlantDoc train images duplicated a test image and 33 were duplicates inside train; all were removed before any training.
- **Background shortcut already visible:** in PlantVillage, the *colour* images of *corn common rust* also have a black background (left column above, row 1), while every other class is shot on a grey/purple sheet. A model can recognise this class from the background alone; we check this with Grad-CAM later. This is the kind of bias reported by Noyan (2022).
- All images are stored at 256×256 (shorter side resized, centre crop); networks use 224×224 crops.

Next: `02_baselines.ipynb` (E1 small CNN, E2 transfer learning)."""),
]
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
for i, c in enumerate(nb.cells):
    c["id"] = f"nb01-{i:02d}"
nbf.write(nb, "notebooks/01_data_preparation.ipynb")
print("written")
