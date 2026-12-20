"""Download PlantVillage (lab) and PlantDoc (field), build the splits, save 256x256 JPEGs.

Run once from the repo root:   python -m src.prepare_data
Safe to re-run: finished steps are skipped. Needs only `git` and Python (no Kaggle account).

Output
    data/processed/pv/<label>/*.jpg       PlantVillage colour images (lab)
    data/processed/pv_seg/<label>/*.jpg   segmented (black background) twins of the pv train images, for E4
    data/processed/pd/<label>/*.jpg       PlantDoc images (field)
    data/splits.csv                       one row per image (see build_splits)

Notes
- PlantVillage is large (~54k images, plus grayscale/segmented copies), so we list its files
  with `git ls-tree` and check out only the sampled ones (partial clone + sparse checkout).
- 87 PlantDoc file names contain characters that Windows does not allow (? : * ...), so a
  normal checkout fails on Windows. We never check PlantDoc out: we read each image straight
  from git (`git cat-file --batch`) and save it under a safe name.
"""
import io
import math
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image, ImageOps

from . import config as C


# ---------------------------------------------------------------- git helpers
def git(repo, *args, stdin=None):
    """Run a git command inside `repo` and return stdout as text."""
    out = subprocess.run(["git", "-C", str(repo), *args], input=stdin,
                         capture_output=True, text=True, check=True, encoding="utf-8")
    return out.stdout


def clone(url, dest, partial):
    """Shallow clone without checkout. partial=True also skips downloading file contents."""
    if (dest / ".git").exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", "--no-checkout", "-q"]
    if partial:
        cmd += ["--filter=blob:none"]
    print("cloning", url, "...")
    subprocess.run(cmd + [url, str(dest)], check=True)


def list_files(repo, folder):
    return [p for p in git(repo, "ls-tree", "-r", "--name-only", "HEAD", folder + "/").splitlines() if p]


def read_blobs(repo, paths):
    """Yield (path, bytes) for files at HEAD without writing them to disk."""
    proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for p in paths:
            proc.stdin.write(f"HEAD:{p}\n".encode("utf-8"))
            proc.stdin.flush()
            header = proc.stdout.readline().decode().split()
            if len(header) != 3:              # "<path> missing"
                print("  missing in git:", p)
                continue
            data = proc.stdout.read(int(header[2]))
            proc.stdout.read(1)                # trailing newline
            yield p, data
    finally:
        proc.stdin.close()
        proc.wait()


def sparse_escape(path):
    """Turn a file path into an exact-match pattern for `git sparse-checkout --no-cone`."""
    for ch in "\\[]*?!#":
        path = path.replace(ch, "\\" + ch)
    return "/" + path


# ---------------------------------------------------------------- image helpers
def to_square(img, size=C.IMG_STORE):
    """Resize the shorter side to `size`, then center-crop to size x size (keeps aspect ratio)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.fit(img, (size, size), method=Image.BICUBIC)


def dhash(img, n=8):
    """64-bit difference hash; equal hashes = (near-)duplicate images."""
    g = img.convert("L").resize((n + 1, n), Image.BILINEAR)
    px = list(g.tobytes())                 # 8-bit grayscale -> one byte per pixel
    bits = [px[r * (n + 1) + c] > px[r * (n + 1) + c + 1] for r in range(n) for c in range(n)]
    return int("".join("1" if b else "0" for b in bits), 2)


def save(img, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "JPEG", quality=95)


# ---------------------------------------------------------------- PlantVillage (lab)
def sample_plantvillage(repo, rng):
    """Pick up to PV_MAX_PER_CLASS colour images per class and split them 70/10/20."""
    rows = []
    for label, pv_dir, _ in C.CLASSES:
        files = sorted(list_files(repo, f"raw/color/{pv_dir}"))
        rng.shuffle(files)
        files = files[: C.PV_MAX_PER_CLASS]
        n = len(files)
        n_tr, n_va = round(n * C.PV_SPLIT["train"]), round(n * C.PV_SPLIT["val"])
        for i, f in enumerate(files):
            split = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
            rows.append(dict(label=label, split=split, source=f))
    return rows


def twin_key(path):
    """Key that links a colour image to its segmented twin.
    Usually raw/color/<cls>/<uuid>___<id>.JPG <-> raw/segmented/<cls>/<uuid>___<id>_final_masked.jpg,
    but in some classes (e.g. corn common rust) the colour file has no '<uuid>___' prefix,
    so we match on the part after the last '___'."""
    cls, name = path.split("/")[-2:]
    stem = name.rsplit(".", 1)[0].replace("_final_masked", "")
    return cls, stem.split("___")[-1]


def prepare_plantvillage(rng):
    repo = C.RAW_DIR / "PlantVillage-Dataset"
    clone(C.PLANTVILLAGE_URL, repo, partial=True)
    rows = sample_plantvillage(repo, rng)

    # check out only the sampled colour images + segmented twins of the train images
    seg_by_key = {}
    for _, pv_dir, _ in C.CLASSES:
        for p in list_files(repo, f"raw/segmented/{pv_dir}"):
            seg_by_key[twin_key(p)] = p
    wanted = [r["source"] for r in rows]
    for r in rows:
        twin = seg_by_key.get(twin_key(r["source"]))
        r["seg_source"] = twin if r["split"] == "train" else None
        if r["seg_source"]:
            wanted.append(twin)
    git(repo, "sparse-checkout", "set", "--no-cone", "--stdin",
        stdin="\n".join(sparse_escape(p) for p in wanted) + "\n")
    print(f"checking out {len(wanted)} PlantVillage files ...")
    git(repo, "checkout", "-q", "HEAD")

    # file names are assigned before the thread pool runs -> same names on every machine
    counter = defaultdict(int)
    for r in rows:
        r["name"] = f"{r['label']}_{counter[r['label']]:04d}.jpg"
        counter[r["label"]] += 1

    def work(r):
        name = r["name"]
        dst = C.PROC_DIR / "pv" / r["label"] / name
        if not dst.exists():
            save(to_square(Image.open(repo / r["source"])), dst)
        res = [dict(path=f"pv/{r['label']}/{name}", label=r["label"], domain="pv",
                    split=r["split"], source=r["source"])]
        if r["seg_source"]:
            sdst = C.PROC_DIR / "pv_seg" / r["label"] / name
            if not sdst.exists():
                save(to_square(Image.open(repo / r["seg_source"])), sdst)
            res.append(dict(path=f"pv_seg/{r['label']}/{name}", label=r["label"],
                            domain="pv_seg", split="train", source=r["seg_source"]))
        return res

    out = []
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(work, rows):
            out.extend(res)
    return out


# ---------------------------------------------------------------- PlantDoc (field)
def prepare_plantdoc(rng):
    repo = C.RAW_DIR / "PlantDoc-Dataset"
    clone(C.PLANTDOC_URL, repo, partial=False)   # ~930 MB, all images needed

    pd_to_label = {pd_dir: label for label, _, pd_dir in C.CLASSES}
    jobs = []
    for split in ("train", "test"):
        for p in list_files(repo, split):
            parts = p.split("/")
            if len(parts) == 3 and parts[1] in pd_to_label:
                jobs.append((split, pd_to_label[parts[1]], p))

    rows, counter, skipped = [], defaultdict(int), []
    meta = {p: (split, label) for split, label, p in jobs}
    for p, data in read_blobs(repo, [p for _, _, p in jobs]):   # streamed, one image at a time
        split, label = meta[p]
        try:
            img = to_square(Image.open(io.BytesIO(data)))
        except Exception as e:                     # a few PlantDoc files are broken
            skipped.append((p, str(e)[:60]))
            continue
        idx = counter[label]
        counter[label] += 1
        name = f"{label}_{idx:04d}.jpg"
        dst = C.PROC_DIR / "pd" / label / name
        if not dst.exists():
            save(img, dst)
        rows.append(dict(path=f"pd/{label}/{name}", label=label, domain="pd",
                         orig_split=split, source=p, dhash=dhash(img)))
    if skipped:
        print(f"skipped {len(skipped)} unreadable PlantDoc files:", skipped[:5])
    return rows


def build_plantdoc_splits(rows, rng):
    """test  = official PlantDoc test split (field test set, never trained on)
    val   = 15% of PlantDoc train per class (early stopping / model selection in E5)
    pool  = the rest of PlantDoc train; E5 uses nested 10/25/50/100% subsets of it.
    Train images that duplicate a test image (same dhash) are removed to avoid leakage."""
    test_hashes = {r["dhash"] for r in rows if r["orig_split"] == "test"}
    seen, by_class, n_leak, n_dup = set(), defaultdict(list), 0, 0
    for r in rows:
        if r["orig_split"] == "test":
            r["split"] = "test"
            continue
        if r["dhash"] in test_hashes:
            r["split"], n_leak = "dropped_leak", n_leak + 1
        elif r["dhash"] in seen:
            r["split"], n_dup = "dropped_dup", n_dup + 1
        else:
            seen.add(r["dhash"])
            by_class[r["label"]].append(r)
    for label, lst in by_class.items():
        rng.shuffle(lst)
        n_val = max(1, round(0.15 * len(lst)))
        pool = lst[n_val:]
        for r in lst[:n_val]:
            r["split"] = "val"
        for rank, r in enumerate(pool):
            r["split"] = "pool"
            # smallest fraction whose nested subset contains this image
            r["fewshot_frac"] = next(f for f in C.FEWSHOT_FRACS
                                     if rank < math.ceil(f * len(pool)))
    print(f"PlantDoc: removed {n_leak} train images duplicated in test, {n_dup} duplicates inside train")
    return rows


# ---------------------------------------------------------------- rebuild from the frozen splits
def materialize(ref):
    """Download and save exactly the images listed in the committed splits file."""
    pv_repo = C.RAW_DIR / "PlantVillage-Dataset"
    clone(C.PLANTVILLAGE_URL, pv_repo, partial=True)
    pv = ref[ref.domain.isin(["pv", "pv_seg"])]
    todo = pv[[not (C.PROC_DIR / p).exists() for p in pv.path]]
    if len(todo):
        git(pv_repo, "sparse-checkout", "set", "--no-cone", "--stdin",
            stdin="\n".join(sparse_escape(s) for s in pv.source) + "\n")
        print(f"checking out {len(pv)} PlantVillage files ...")
        git(pv_repo, "checkout", "-q", "HEAD")
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda r: save(to_square(Image.open(pv_repo / r.source)), C.PROC_DIR / r.path),
                        todo.itertuples()))

    pd_repo = C.RAW_DIR / "PlantDoc-Dataset"
    pdr = ref[(ref.domain == "pd") & ~ref.split.str.startswith("dropped")]
    todo = pdr[[not (C.PROC_DIR / p).exists() for p in pdr.path]]
    if len(todo):
        clone(C.PLANTDOC_URL, pd_repo, partial=False)
        dst = dict(zip(todo.source, todo.path))
        print(f"saving {len(dst)} PlantDoc files ...")
        for src, data in read_blobs(pd_repo, list(dst)):
            save(to_square(Image.open(io.BytesIO(data))), C.PROC_DIR / dst[src])


# ---------------------------------------------------------------- main
def main():
    if C.REF_SPLITS.exists():                 # normal case: reproduce the committed splits
        ref = pd.read_csv(C.REF_SPLITS)
        materialize(ref)
        C.SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
        ref.to_csv(C.SPLITS_CSV, index=False)
        print(ref.groupby(["domain", "split"]).size().to_string())
        print("saved", C.SPLITS_CSV)
        return
    # first run only (done once by the team): sample the images and freeze the splits
    rng = random.Random(C.SEED)
    pv_rows = prepare_plantvillage(rng)
    pd_rows = build_plantdoc_splits(prepare_plantdoc(rng), rng)
    df = pd.DataFrame(pv_rows + pd_rows)
    df = df.drop(columns=["dhash"], errors="ignore")
    C.SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.SPLITS_CSV, index=False)
    C.REF_SPLITS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.REF_SPLITS, index=False)      # commit this file
    print(df.groupby(["domain", "split"]).size().to_string())
    print("saved", C.SPLITS_CSV)


if __name__ == "__main__":
    main()
