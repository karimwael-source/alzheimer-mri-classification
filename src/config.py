"""Central configuration: paths, seed, class names, hyperparameters.

Every script imports from here so that the whole experiment is defined in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_IMAGES = ROOT / "data" / "images"          # decoded PNGs, one folder per class
SPLITS_CSV = ROOT / "data" / "splits.csv"        # the single source of truth for train/val/test
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = ROOT / "models"

SEED = 42

# Dataset (Hugging Face mirror of the public 4-class "Alzheimer MRI" Kaggle dataset)
HF_REPO = "Falah/Alzheimer_MRI"
HF_REVISION = "daac24f9597236b45837d82f7eb9c9ad1f8c60c8"   # pinned commit for reproducibility
HF_FILES = {
    "train": "data/train-00000-of-00001-c08a401c53fe5312.parquet",
    "test": "data/test-00000-of-00001-44110b9df98c5585.parquet",
}
# Label ids exactly as documented on the dataset card
CLASS_NAMES = ["Mild_Demented", "Moderate_Demented", "Non_Demented", "Very_Mild_Demented"]
SHORT_NAMES = ["Mild", "Moderate", "NonDem", "VeryMild"]

# Splitting
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)   # train / val / test
NEAR_DUP_CORR = 0.98                    # 64x64 pixel correlation linking two images into one group

# Image preprocessing
IMG_SIZE = 128          # native resolution of the dataset; upsampling adds no information
CNN_INPUT = 224         # ResNet-18 input size (ImageNet pre-training resolution)

# Handcrafted features
LBP_P, LBP_R = 8, 1
GLCM_DISTANCES = [1, 2, 4]
GLCM_ANGLES_DEG = [0, 45, 90, 135]
HIST_BINS = 32

# ResNet-18 training
BATCH_SIZE = 32
EPOCHS = 10
LR_HEAD = 1e-3
LR_BACKBONE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 3
NUM_WORKERS = 4

# Primary task: 3 classes. Moderate_Demented holds only 2 subjects (64 slices), which cannot
# be spread over train/val/test at subject level, so it is merged with Mild_Demented.
TASK_CLASSES = ["Non_Demented", "Very_Mild_Demented", "Mild_or_Moderate_Demented"]
TASK_SHORT = ["NonDem", "VeryMild", "Mild/Mod"]
TASK_MAP = {"Non_Demented": 0, "Very_Mild_Demented": 1,
            "Mild_Demented": 2, "Moderate_Demented": 2}

# Split schemes stored in splits.csv:
#   split_subject : leakage-aware, whole similarity groups (inferred MRI volumes) per partition  [PRIMARY]
#   split_image   : naive random image-level split, as in many public notebooks               [LEAKAGE DEMO]
SPLIT_SCHEMES = ["split_subject", "split_image"]
