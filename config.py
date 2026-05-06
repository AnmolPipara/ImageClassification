import os

# ---- DIRECTORY PATHS ----
# Updated automatically for version 2 flat directory structure!
DATA_DIR = os.path.expanduser("~/.cache/kagglehub/datasets/ashfakyeafi/cat-dog-images-for-classification/versions/2/cat_dog")

MODEL_SAVE_PATH = "best_model.pth"

# ---- HYPERPARAMETERS ----
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 5
IMAGE_SIZE = 224 # Required size for ResNet

# Model parameters
NUM_CLASSES = 2
