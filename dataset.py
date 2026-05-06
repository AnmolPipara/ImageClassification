import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import config

class CatDogDataset(Dataset):
    """
    Custom Dataset to read images from a flat directory instead of ImageFolder.
    It determines the class based on the filename (e.g., 'cat.123.jpg').
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        self.classes = ['Cat', 'Dog']

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        # Parse label from filename ("cat.123.jpg" -> "cat")
        label_str = img_name.split('.')[0].lower()
        label = 0 if label_str == 'cat' else 1
        
        return image, label

def get_data_loaders():
    # Define transformations for training and validation
    train_transforms = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if not os.path.exists(config.DATA_DIR):
        print(f"Data directory '{config.DATA_DIR}' not found.")
        return None, None, None

    # Use our custom dataset handler for the version 2 dataset structure
    full_dataset = CatDogDataset(root_dir=config.DATA_DIR, transform=train_transforms)

    if len(full_dataset) == 0:
        print(f"No images found in {config.DATA_DIR}.")
        return None, None, None

    # Split into train (80%) and validation (20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Assign correct transforms (we don't want augmentation on validation)
    # Using a small hack for Subset to avoid recreating a custom Subset class
    val_dataset.dataset.transform = val_transforms

    # num_workers=0 is safer on Windows to avoid BrokenPipeErrors during training
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=0
    )

    class_names = full_dataset.classes
    return train_loader, val_loader, class_names

if __name__ == "__main__":
    train_loader, val_loader, class_names = get_data_loaders()
    if train_loader:
        print(f"Classes found: {class_names}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
