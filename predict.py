import torch
import sys
from PIL import Image
from torchvision import transforms
import config
from model import get_model

def predict(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Setup transformations (needs to match validation transforms)
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Load model architecture
    model = get_model(num_classes=config.NUM_CLASSES)
    
    # Load trained weights
    try:
        model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=device))
    except FileNotFoundError:
        print(f"Model file '{config.MODEL_SAVE_PATH}' not found. Please run train.py first.")
        return
        
    model = model.to(device)
    model.eval() # Set model to evaluation mode
    
    # 3. Load and process input image
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Could not open image {image_path}: {e}")
        return
        
    image_tensor = transform(image).unsqueeze(0).to(device) # Add batch dimension (B, C, H, W)
    
    # 4. Predict
    # Class order usually matches alphabetical folder names in ImageFolder
    class_names = ['Cat', 'Dog'] 
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        _, predicted_class = torch.max(outputs, 1)
        
        predicted_idx = predicted_class.item()
        confidence = probabilities[predicted_idx].item()
        
    print(f"--- Prediction Results ---")
    print(f"Predicted Class: {class_names[predicted_idx]}")
    print(f"Confidence Score: {confidence * 100:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        predict(sys.argv[1])
