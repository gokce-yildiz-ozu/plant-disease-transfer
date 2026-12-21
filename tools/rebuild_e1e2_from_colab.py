"""Rebuild results/ and the E1/E2 line + bar figures from the outputs saved in
notebooks/02_baselines_E1_E2.ipynb.

Why: on 21 Dec 2026 the Colab runtime ended before results/ and figures/ were pushed, but the
notebook (with all printed epoch logs and tables) was saved. Every number here is parsed from
those outputs; nothing is re-trained. Run from the repo root:  python tools/rebuild_e1e2_from_colab.py
"""
import re
import sys
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

nb = nbformat.read(ROOT / "notebooks" / "02_baselines_E1_E2.ipynb", 4)
EPOCH = re.compile(r"accuracy: ([\d.]+) - loss: ([\d.]+) - val_accuracy: ([\d.]+) - val_loss: ([\d.]+) - sec: ([\d.]+)")
METRICS = re.compile(r"\{'lab_acc'.*?\}")


def cell_with(text):
    return next(c for c in nb.cells if c.cell_type == "code" and text in c.source)


def history(cell, stages):
    logs = [o.text for o in cell.outputs if o.output_type == "stream" and "val_accuracy" in o.text]
    rows = []
    for stage, txt in zip(stages, logs):
        for m in EPOCH.finditer(txt):
            a, l, va, vl, s = map(float, m.groups())
            rows.append(dict(stage=stage, accuracy=a, loss=l, val_accuracy=va, val_loss=vl, sec=s))
    h = pd.DataFrame(rows)
    h.insert(0, "epoch", range(1, len(h) + 1))
    return h


def metrics(cell):
    txt = "".join(o.text for o in cell.outputs if o.output_type == "stream")
    return eval(METRICS.findall(txt)[-1])          # printed dict, rounded to 3 decimals


runs = {
    "E1_small_cnn": ("small_cnn", cell_with("M.small_cnn()"), ["scratch"], 396795, 395835),
    "E2_efficientnet_b0": ("efficientnet_b0", cell_with('train_transfer("efficientnet_b0"'), ["head", "finetune"], 4084158, 3164471),
    "E2_resnet50": ("resnet50", cell_with('train_transfer("resnet50"'), ["head", "finetune"], 23643035, 15008795),
}
# 4-decimal values come from the results table printed in section 6
table = cell_with('res[cols]').outputs[0]["data"]["text/plain"]
C.RESULTS_DIR.mkdir(exist_ok=True)
rows, histories = [], {}
for exp, (model, cell, stages, total, trainable) in runs.items():
    h = history(cell, stages)
    h.to_csv(C.RESULTS_DIR / f"history_{exp}.csv", index=False)
    histories[exp] = h
    nums = [float(x) for x in re.search(rf"{exp}\s+(.*)", table).group(1).split()]
    rows.append(dict(exp=exp, model=model, params_total=total, params_trainable_last=trainable,
                     epochs=len(h), sec_per_epoch=round(h.sec.mean(), 1),
                     best_val_acc=round(h.val_accuracy.max(), 4), **metrics(cell),
                     notes="Colab T4, 21 Dec 2026"))
res = pd.DataFrame(rows).set_index("exp")
# The printed table (section 6) holds 4-decimal values, wrapped into two blocks with the same
# row names: 1st block = params_total epochs sec_per_epoch lab_acc lab_f1,
#             2nd block = field_acc field_f1 field_all_acc field_all_f1 gap_acc
seen = {}
for line in table.splitlines():
    parts = line.split()
    if len(parts) != 6 or parts[0] not in res.index:
        continue
    block = seen.get(parts[0], 0)
    seen[parts[0]] = block + 1
    vals = [float(p) for p in parts[1:]]
    if block == 0:
        res.loc[parts[0], ["lab_acc", "lab_f1"]] = vals[3:5]
    else:
        res.loc[parts[0], ["field_acc", "field_f1", "field_all_acc", "field_all_f1", "gap_acc"]] = vals
res.reset_index().to_csv(C.RESULTS_DIR / "results.csv", index=False)
print(res[["lab_acc", "field_acc", "field_all_acc", "gap_acc", "epochs", "sec_per_epoch"]])

# figures: same plotting code as notebook 02 (with the label-overlap fix)
src = open(ROOT / "tools" / "build_nb02.py", encoding="utf-8").read()
plots = [c for c in re.findall(r'code\("""(.*?)"""\)', src, re.S)
         if "fig_e1e2_curves" in c or "fig_e1e2_lab_vs_field" in c]
import matplotlib
matplotlib.use("Agg")
env = {"C": C, "res": res, "histories": histories}
for code in plots:                       # curves cell first: it imports plt and numpy
    exec(code.replace("plt.show()", ""), env)
print("figures saved to", C.FIG_DIR)
