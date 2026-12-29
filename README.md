# From Lab to Field: Transfer Learning for Robust Plant Disease Classification

CS 466 Deep Learning, Özyeğin University, Fall 2026 – Term Project (Applications track)
Team: Tolga Gümüşten, Erkin Arıkan, Serap Gökçe Yıldız

![Lab vs. field images](figures/fig_lab_vs_field.jpg)

Models trained on clean lab photos of leaves (PlantVillage) reach 98.5% accuracy but only 33.1% on real field photos (PlantDoc). We measure this **lab-to-field gap** on 27 shared classes and test three ways to reduce it: strong data augmentation, background randomization and few-shot fine-tuning on field images.

## Key findings

- **Domain shift, not overfitting.** EfficientNet-B0 reaches 98.5% on lab images but only 33.1% in the field, while its train and validation accuracy stay close (99.7% vs. 98.5%).
- **Without field data, only background randomization helps, and only a little.** On the 236-image field test, E3 adds +0.4 and E4 +1.2 points, both within noise; on all 2,528 PlantDoc images, E4 raises accuracy from 26.0% to 30.9%.
- **A few labelled field images help most.** Fine-tuning E4 on 205 field images raises field accuracy from 34.3% to 47.5%, and on all 1,948 images to 63.1%; the cost is catastrophic forgetting (lab accuracy 94.9% → 87.2%).
- **Grad-CAM shows shortcut learning.** On a lab image of corn common rust, E2 is correct but attends to the black background; after fine-tuning, E5 attends to the rust spots in field images.

## Experiments

| ID | Model | Training data | Question |
|---|---|---|---|
| E1 | Small CNN from scratch | PlantVillage | Lower bound |
| E2 | EfficientNet-B0, ResNet50 (ImageNet) | PlantVillage | How large is the gap with transfer learning? |
| E3 | E2 EfficientNet-B0 + strong augmentation | PlantVillage | Does augmentation help in the field? |
| E4 | E2 EfficientNet-B0 + background randomization | PlantVillage (segmented leaves on DTD textures) | Does removing the background shortcut help? |
| E5 | E4 + fine-tuning | 10/25/50/100% of the PlantDoc train pool only, 3 seeds | How much field data closes the gap? |

Every model is evaluated on the PlantVillage test split (lab, n = 2,755) and the official PlantDoc test split (field, n = 236). Metrics: accuracy, macro-F1, gap = lab − field accuracy.

## Results

| Model | Lab acc | Field acc | Field macro-F1 | Gap |
|---|---|---|---|---|
| E1 small CNN | 91.7 | 8.9 | 7.6 | 82.8 |
| E2 EfficientNet-B0 | 98.5 | 33.1 | 29.5 | 65.4 |
| E2 ResNet50 | 98.1 | 28.8 | 23.1 | 69.3 |
| E3 strong augmentation | 98.4 | 33.5 | 30.3 | 64.9 |
| E4 background randomization | 94.9 | 34.3 | 32.5 | 60.6 |
| E5 + 205 field images (10%) | 91.6 ± 1.5 | 47.5 ± 2.4 | 46.9 ± 2.6 | 44.1 |
| E5 + 499 field images (25%) | 90.1 ± 1.9 | 54.0 ± 0.2 | 53.3 ± 1.3 | 36.1 |
| E5 + 982 field images (50%) | 88.7 ± 0.6 | 56.4 ± 1.5 | 55.4 ± 1.5 | 32.3 |
| E5 + 1,948 field images (100%) | 87.2 ± 1.2 | 63.1 ± 1.5 | 62.2 ± 1.2 | 24.1 |

All numbers in %, gap in points. E5: mean ± std over seeds 42/43/44. With 236 field test images the 95% confidence interval is about ±6 points, so the field gains of E3 and E4 are within noise there; on all 2,528 PlantDoc images (±1.7 points), E4 improves from 26.0% to 30.9%, while E3 does not. Random guessing: 3.7%.

![E5 few-shot curve](figures/e5_fewshot_curve.png)

![Grad-CAM of E2, E4 and E5](figures/gradcam_E2_E4_E5.png)

Full analysis, epoch comparison and McNemar tests: [final report](docs/report.pdf).

## Team and contributions

| Member | Contribution |
|---|---|
| Tolga Gümüşten | Data pipeline and `src/` modules, E1/E2 baselines (notebooks 01–02), report Sections 1–3 and 5.1–5.3, Abstract and Conclusion |
| Erkin Arıkan | E3 strong augmentation and E4 background randomization (notebook 03), report Sections 4.3, 4.4, 5.4, 5.5 |
| Serap Gökçe Yıldız | E5 few-shot fine-tuning with repeated runs and McNemar tests, Grad-CAM analysis (notebook 04), report sections 4.5, 5.6, 5.7 |

## Repository layout

```
src/config.py          paths, seed, class mapping, plot colours (single source of truth)
src/prepare_data.py    downloads both datasets and saves exactly the images in splits/
src/data.py            tf.data pipelines (random 224 crop + flip for training, centre crop for testing)
src/models.py          small CNN (E1), EfficientNet-B0 / ResNet50 transfer models (E2-E5)
src/train.py           training, evaluation (accuracy, macro-F1, gap), result logging
splits/splits.csv.gz   frozen train/val/test lists
notebooks/01_data_preparation.ipynb   data, class mapping, Data-section figures
notebooks/02_baselines_E1_E2.ipynb    E1 + E2 baselines
notebooks/03_E3_E4_robustness.ipynb   E3 strong augmentation, E4 background randomization
notebooks/04_fewshot_gradcam.ipynb    E5 few-shot fine-tuning (3 seeds, McNemar) + Grad-CAM
figures/               figures used in the report
results/               CSV tables of results
tools/                 scripts that generate the notebooks
docs/report.pdf        final report (15 pages)
data/                  datasets (created by prepare_data, NOT in git)
```

## Setup

Requirements: Python 3.10–3.12 and git.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m src.prepare_data         # ~1.2 GB download, a few minutes
```

Then open the notebooks in VS Code or Jupyter, in numerical order.

### Google Colab (GPU)

1. Open a notebook from `notebooks/` in Colab: *File → Open notebook → GitHub* → `gokce-yildiz-ozu/plant-disease-transfer`.
2. *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.
3. The first cell downloads the data to Colab's local disk (~3 min per session). Model weights are not in the repo; E5 retrains its starting model (E4) in the same session.

## Data sources

- PlantVillage: D. P. Hughes, M. Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, arXiv:1511.08060, 2015. https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc: D. Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD 2020. https://github.com/pratikkayal/PlantDoc-Dataset
- DTD (backgrounds for E4): M. Cimpoi et al., *Describing Textures in the Wild*, CVPR 2014. https://www.robots.ox.ac.uk/~vgg/data/dtd/

## Code we build on

- CS 466 course notebooks (week 6: pretrained CNNs, data augmentation).
- Keras Applications (EfficientNet-B0, ResNet50 with ImageNet weights).
- Keras Grad-CAM example by F. Chollet (https://keras.io/examples/vision/grad_cam/), adapted to our nested EfficientNet-B0 model.

All of these are cited in the report, as required by the project guidelines.

## AI usage

Parts of the code and documentation were written with the help of Claude (Anthropic). All results come from our own runs; the team reviewed and is responsible for all content.

