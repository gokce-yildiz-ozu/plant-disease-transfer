"""Shared settings for the CS 466 term project (lab-to-field plant disease classification).

Every notebook imports this file, so paths, seeds and the class list are defined once.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
# Repo root = parent of src/. DATA_DIR can be moved (e.g. to Google Drive on Colab)
# with the environment variable CS466_DATA_DIR, so data is not downloaded every session.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CS466_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"              # sparse git clones of the two datasets
PROC_DIR = DATA_DIR / "processed"       # resized 256x256 JPEGs used for training
SPLITS_CSV = DATA_DIR / "splits.csv"    # one row per image: path, label, domain, split
# Frozen copy of the splits, committed to git: every team member and Colab session trains and
# tests on exactly the same images, whatever their Python/Pillow versions.
REF_SPLITS = ROOT / "splits" / "splits.csv.gz"
# Model weights: on Colab point this to Google Drive (CS466_MODELS_DIR) so later experiments
# (E5 fine-tunes the best E3/E4 model) can reuse them in a new session.
MODELS_DIR = Path(os.environ.get("CS466_MODELS_DIR", ROOT / "models"))
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

PLANTVILLAGE_URL = "https://github.com/spMohanty/PlantVillage-Dataset"
PLANTDOC_URL = "https://github.com/pratikkayal/PlantDoc-Dataset"

# ---------------------------------------------------------------- data settings
SEED = 42
IMG_STORE = 256          # size of the stored images (PlantVillage is already 256x256)
IMG_SIZE = 224           # network input size (random/center 224 crop of the 256 image)

# PlantVillage (lab) sampling: at most PV_MAX_PER_CLASS images per class, split 70/10/20.
# Capping keeps the classes closer to balanced and makes CPU / free-Colab training feasible.
PV_MAX_PER_CLASS = 550
PV_SPLIT = {"train": 0.70, "val": 0.10, "test": 0.20}

# PlantDoc (field) train images form the few-shot pool for E5; nested fractions.
FEWSHOT_FRACS = (0.10, 0.25, 0.50, 1.00)

# ---------------------------------------------------------------- classes
# (our label, PlantVillage folder in raw/color, PlantDoc folder in train/ and test/)
# 27 of the 28 PlantDoc classes exist in PlantVillage. "Tomato two spotted spider mites
# leaf" is dropped: PlantDoc has only 2 train and 0 test images of it.
CLASSES = [
    ("apple_scab",              "Apple___Apple_scab",                                   "Apple Scab Leaf"),
    ("apple_healthy",           "Apple___healthy",                                      "Apple leaf"),
    ("apple_rust",              "Apple___Cedar_apple_rust",                             "Apple rust leaf"),
    ("pepper_healthy",          "Pepper,_bell___healthy",                               "Bell_pepper leaf"),
    ("pepper_bacterial_spot",   "Pepper,_bell___Bacterial_spot",                        "Bell_pepper leaf spot"),
    ("blueberry_healthy",       "Blueberry___healthy",                                  "Blueberry leaf"),
    ("cherry_healthy",          "Cherry_(including_sour)___healthy",                    "Cherry leaf"),
    ("corn_gray_leaf_spot",     "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",   "Corn Gray leaf spot"),
    ("corn_northern_blight",    "Corn_(maize)___Northern_Leaf_Blight",                  "Corn leaf blight"),
    ("corn_common_rust",        "Corn_(maize)___Common_rust_",                          "Corn rust leaf"),
    ("peach_healthy",           "Peach___healthy",                                      "Peach leaf"),
    ("potato_early_blight",     "Potato___Early_blight",                                "Potato leaf early blight"),
    ("potato_late_blight",      "Potato___Late_blight",                                 "Potato leaf late blight"),
    ("raspberry_healthy",       "Raspberry___healthy",                                  "Raspberry leaf"),
    ("soybean_healthy",         "Soybean___healthy",                                    "Soyabean leaf"),
    ("squash_powdery_mildew",   "Squash___Powdery_mildew",                              "Squash Powdery mildew leaf"),
    ("strawberry_healthy",      "Strawberry___healthy",                                 "Strawberry leaf"),
    ("tomato_early_blight",     "Tomato___Early_blight",                                "Tomato Early blight leaf"),
    ("tomato_septoria",         "Tomato___Septoria_leaf_spot",                          "Tomato Septoria leaf spot"),
    ("tomato_healthy",          "Tomato___healthy",                                     "Tomato leaf"),
    ("tomato_bacterial_spot",   "Tomato___Bacterial_spot",                              "Tomato leaf bacterial spot"),
    ("tomato_late_blight",      "Tomato___Late_blight",                                 "Tomato leaf late blight"),
    ("tomato_mosaic_virus",     "Tomato___Tomato_mosaic_virus",                         "Tomato leaf mosaic virus"),
    ("tomato_yellow_curl",      "Tomato___Tomato_Yellow_Leaf_Curl_Virus",               "Tomato leaf yellow virus"),
    ("tomato_leaf_mold",        "Tomato___Leaf_Mold",                                   "Tomato mold leaf"),
    ("grape_healthy",           "Grape___healthy",                                      "grape leaf"),
    ("grape_black_rot",         "Grape___Black_rot",                                    "grape leaf black rot"),
]
CLASS_NAMES = [c[0] for c in CLASSES]
NUM_CLASSES = len(CLASSES)

# ---------------------------------------------------------------- plot colours
# Same two colours in every figure of the report: lab (PlantVillage) = blue, field (PlantDoc) = orange.
# Categorical slots 1-2 of the dataviz default palette (validated for colour-blind readers).
COLOR_LAB = "#257de0"
COLOR_FIELD = "#f47230"
# One colour per model in training-curve figures (validated colour-blind-safe set; lines are also
# labelled directly). Lab/field colours above are kept for the lab-vs-field comparison.
MODEL_COLORS = {"small_cnn": "#00b894", "efficientnet_b0": "#6a4ce2", "resnet50": "#f2a600"}
MODEL_LABELS = {"small_cnn": "Small CNN (scratch)", "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50"}
