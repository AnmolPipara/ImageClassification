import torch
import torch.nn as nn
from torchvision import models

def get_model(num_classes):
    """
    Returns a pre-trained ResNet-18 model modified for our specific number of classes.
    """
    # Load a pre-trained ResNet-18 model
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    
    # Freeze early layers (optional, to speed up training & prevent overfitting on small data)
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final fully connected layer for our specific number of classes
    num_ftrs = model.fc.in_features
    # We want requires_grad=True for the new layer only
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model

if __name__ == "__main__":
    import config
    model = get_model(config.NUM_CLASSES)
    print("Model initialized successfully.")
    print("Final layer size:", model.fc)
