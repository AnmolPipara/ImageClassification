import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import config
from dataset import get_data_loaders
from model import get_model

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 1. Get Data
    train_loader, val_loader, class_names = get_data_loaders()
    if train_loader is None:
        print("Failed to initialize dataloaders. Exiting.")
        return
        
    print(f"Classes: {class_names}")

    # 2. Setup Model
    model = get_model(num_classes=config.NUM_CLASSES)
    model = model.to(device)

    # 3. Setup Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    # Notice we only optimize the fully connected layer because we froze the rest
    optimizer = optim.Adam(model.fc.parameters(), lr=config.LEARNING_RATE)

    # 4. Training Loop
    best_val_acc = 0.0

    for epoch in range(config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in tqdm(train_loader, desc="Training"):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
        print(f"Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.4f}")
        
        # Save best model
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            print("Validation accuracy improved, saving model...")
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)

if __name__ == "__main__":
    train()
