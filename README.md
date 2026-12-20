# From Lab to Field: Transfer Learning for Robust Plant Disease Classification

CS 466 Deep Learning, Fall 2026 – Term Project (Applications track)

Models trained on clean lab photos of leaves (PlantVillage) reach ~99% accuracy but fail on real field photos (PlantDoc). We measure this **lab-to-field gap** on 27 shared classes and test three ways to reduce it: strong data augmentation, background randomization and few-shot fine-tuning on field images.

## Experiments

| ID | Model | Training data | Question |
|---|---|---|---|
| E1 | Small CNN from scratch | PlantVillage | Lower bound |
| E2 | EfficientNet-B0, ResNet50 (ImageNet) | PlantVillage | How large is the gap with transfer learning? |
| E3 | Best E2 + strong augmentation | PlantVillage | Does augmentation help in the field? |
| E4 | Best E2 + background randomization | PlantVillage (segmented leaves) | Does removing the background shortcut help? |
| E5 | Best E3/E4 + fine-tuning | + 10/25/50/100% of PlantDoc train | How much field data closes the gap? |

Every model is evaluated on the PlantVillage test split (lab) and the official PlantDoc test split (field). Metrics: accuracy, macro-F1, gap = lab − field.

## Repository layout

```
src/config.py          paths, seed, class mapping, plot colours (single source of truth)
src/prepare_data.py    downloads both datasets and saves exactly the images in splits/
src/data.py            tf.data pipelines (random 224 crop + flip for training, centre crop for testing)
src/models.py          small CNN (E1), EfficientNet-B0 / ResNet50 transfer models (E2-E5)
src/train.py           training, evaluation (accuracy, macro-F1, gap), result logging
splits/splits.csv.gz   frozen train/val/test lists (same data for everyone)
notebooks/01_data_preparation.ipynb   data, class mapping, Data-section figures
notebooks/02_baselines_E1_E2.ipynb    E1 + E2, run on a Colab GPU (~20-30 min)
figures/               figures used in the report
results/               CSV tables of results
tools/                 scripts that generate the notebooks
data/                  datasets (created by prepare_data, NOT in git)
```

## Setup

Requirements: Python 3.10–3.12 and git.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.prepare_data         # ~1.2 GB download, a few minutes; same images for everyone
```

Then open the notebooks in VS Code or Jupyter, in numerical order.

### Google Colab (GPU)

1. colab.research.google.com → *File → Open notebook → GitHub* → this repo → pick the notebook.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. The first cell asks for a GitHub token to clone this private repo and access to Google Drive. Data is downloaded to Colab's local disk (~3 min each session); trained weights go to `MyDrive/cs466_models` so later experiments can reuse them.
   Token: GitHub → Settings → Developer settings → Fine-grained tokens → *Only select repositories*: this repo, *Contents: Read-only*. Do not paste the token into any file.

## Team workflow

```bash
git pull                     # before you start
git add <files>
git commit -m "short message"
git push                     # when you are done
```

Never commit `data/` or model weights (`.gitignore` already excludes them).

## Data sources

- PlantVillage: D. P. Hughes, M. Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, arXiv:1511.08060, 2015. https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc: D. Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD 2020. https://github.com/pratikkayal/PlantDoc-Dataset

## Code we build on

- CS 466 course notebooks (week 6: pretrained CNNs, data augmentation).
- Keras Applications (EfficientNet-B0, ResNet50 with ImageNet weights).

All of these are cited in the report, as required by the project guidelines.

## AI usage

Parts of the code and documentation were written with the help of Claude (Anthropic). All results come from our own runs; the team reviewed and is responsible for all content.
