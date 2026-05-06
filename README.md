# PyTorch Dog vs Cat Classifier

A modular PyTorch project for image classification using Transfer Learning (ResNet-18).

## Setup Instructions

1. **Install Dependencies**
   Make sure you have Python installed, then install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Dataset**
   Run the download script to fetch the dataset from Kaggle:
   ```bash
   python download_data.py
   ```
   *Note: This script will print the path where the dataset is saved. You may need to copy that path and update the `DATA_DIR` variable in `config.py` if the folder structure requires it.*

3. **Train the Model**
   Run the training loop:
   ```bash
   python train.py
   ```
   The model will download ResNet-18 weights, train on the dataset, and save the best performing model as `best_model.pth`.

4. **Predict an Image**
   To test the model on a new image:
   ```bash
   python predict.py path/to/your/test_image.jpg
   ```
