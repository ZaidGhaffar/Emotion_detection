import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from tqdm import tqdm

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class EmotionDataset(Dataset):
    """Custom dataset for emotion detection from YOLO format AffectNet"""
    
    def __init__(self, images_dir, labels_dir, transform=None, use_yolo_format=True):
        """
        Args:
            images_dir (str): Directory with all the images
            labels_dir (str): Directory with YOLO format label files
            transform (callable, optional): Optional transform to be applied on a sample
            use_yolo_format (bool): Whether to use YOLO format labels
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.use_yolo_format = use_yolo_format
        
        # Get all image files
        self.image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            self.image_files.extend(Path(images_dir).glob(ext))
        
        # AffectNet original 8 emotions to your 4 emotions mapping
        # Original: 0=Neutral, 1=Happy, 2=Sad, 3=Surprise, 4=Fear, 5=Disgust, 6=Anger, 7=Contempt
        self.affectnet_to_custom = {
            0: 3,  # Neutral -> Neutral
            1: 3,  # Happy -> Neutral (or could be separate class)
            2: 1,  # Sad -> Stress
            3: 2,  # Surprise -> Anxiety (or could be neutral)
            4: 2,  # Fear -> Anxiety
            5: 1,  # Disgust -> Stress
            6: 1,  # Anger -> Stress
            7: 1,  # Contempt -> Stress
        }
        
        # Filter out images without corresponding label files
        self.valid_samples = []
        for img_path in self.image_files:
            label_path = Path(labels_dir) / f"{img_path.stem}.txt"
            if label_path.exists():
                self.valid_samples.append((str(img_path), str(label_path)))
        
    def __len__(self):
        return len(self.valid_samples)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        img_path, label_path = self.valid_samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.use_yolo_format:
            # Read YOLO format label
            with open(label_path, 'r') as f:
                line = f.readline().strip()
                if line:
                    parts = line.split()
                    affectnet_class = int(parts[0])
                    # Convert AffectNet class to your custom classes
                    label = self.affectnet_to_custom.get(affectnet_class, 3)  # default to neutral
                    
                    # Extract bounding box coordinates (if needed for cropping)
                    if len(parts) >= 5:
                        center_x, center_y, width, height = map(float, parts[1:5])
                        # Convert normalized coordinates to pixel coordinates
                        img_width, img_height = image.size
                        x1 = int((center_x - width/2) * img_width)
                        y1 = int((center_y - height/2) * img_height)
                        x2 = int((center_x + width/2) * img_width)
                        y2 = int((center_y + height/2) * img_height)
                        
                        # Crop face region (optional - you can enable this for better results)
                        # image = image.crop((max(0, x1), max(0, y1), min(img_width, x2), min(img_height, y2)))
                else:
                    label = 3  # default to neutral if no label found
        else:
            # Handle other label formats here
            label = 3
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

class EmotionResNet(nn.Module):
    """ResNet18 based emotion detection model"""
    
    def __init__(self, num_classes=4, pretrained=True):
        super(EmotionResNet, self).__init__()
        
        # Load pretrained ResNet18
        self.resnet18 = models.resnet18(pretrained=pretrained)
        
        # Modify the final layer for our 4 emotions
        num_features = self.resnet18.fc.in_features
        self.resnet18.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.resnet18(x)

def get_transforms():
    """Define data transforms for training and validation"""
    
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

def create_data_loaders(train_images_dir, train_labels_dir, val_images_dir, val_labels_dir, batch_size=32):
    """Create data loaders for training and validation with YOLO format"""
    
    train_transforms, val_transforms = get_transforms()
    
    train_dataset = EmotionDataset(
        images_dir=train_images_dir,
        labels_dir=train_labels_dir,
        transform=train_transforms,
        use_yolo_format=True
    )
    
    val_dataset = EmotionDataset(
        images_dir=val_images_dir,
        labels_dir=val_labels_dir,
        transform=val_transforms,
        use_yolo_format=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    return train_loader, val_loader

def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=0.001):
    """Train the emotion detection model"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Training'):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} - Validation'):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Update learning rate
        scheduler.step()
        
        # Save metrics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print('-' * 50)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_emotion_model.pth')
            print(f'New best model saved with validation accuracy: {val_acc:.2f}%')
    
    return train_losses, val_losses, train_accuracies, val_accuracies

def evaluate_model(model, test_loader):
    """Evaluate the model and generate classification report"""
    
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating'):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Classification report
    emotion_names = ['Drowsiness', 'Stress', 'Anxiety', 'Neutral']
    report = classification_report(all_labels, all_predictions, 
                                 target_names=emotion_names, output_dict=True)
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=emotion_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=emotion_names, yticklabels=emotion_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
    return report

def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """Plot training history"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot losses
    ax1.plot(train_losses, label='Training Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracies
    ax2.plot(train_accuracies, label='Training Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

def predict_emotion(model, image_path, transform):
    """Predict emotion from a single image"""
    
    model.eval()
    emotion_names = ['Drowsiness', 'Stress', 'Anxiety', 'Neutral']
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        _, predicted = torch.max(outputs, 1)
    
    predicted_emotion = emotion_names[predicted.item()]
    confidence = probabilities[predicted.item()].item() * 100
    
    return predicted_emotion, confidence, probabilities.cpu().numpy()

# Main execution
if __name__ == "__main__":
    # Configuration
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    
    # File paths for YOLO format dataset (modify these according to your dataset structure)
    TRAIN_IMAGES_DIR = "path/to/train/images"
    TRAIN_LABELS_DIR = "path/to/train/labels"
    VAL_IMAGES_DIR = "path/to/val/images"  
    VAL_LABELS_DIR = "path/to/val/labels"
    TEST_IMAGES_DIR = "path/to/test/images"
    TEST_LABELS_DIR = "path/to/test/labels"
    
    print("Initializing Emotion Detection Model...")
    
    # Initialize model
    model = EmotionResNet(num_classes=4, pretrained=True)
    model = model.to(device)
    
    print(f"Model architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create data loaders (uncomment when you have the dataset ready)
    # train_loader, val_loader = create_data_loaders(
    #     TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR, VAL_IMAGES_DIR, VAL_LABELS_DIR, BATCH_SIZE
    # )
    
    # Train the model (uncomment when ready to train)
    # print("Starting training...")
    # train_losses, val_losses, train_accs, val_accs = train_model(
    #     model, train_loader, val_loader, NUM_EPOCHS, LEARNING_RATE
    # )
    
    # Plot training history
    # plot_training_history(train_losses, val_losses, train_accs, val_accs)
    
    # Load best model for evaluation
    # model.load_state_dict(torch.load('best_emotion_model.pth'))
    
    # Create test loader and evaluate (uncomment when ready)
    # test_dataset = EmotionDataset(TEST_IMAGES_DIR, TEST_LABELS_DIR, test_transforms, use_yolo_format=True)
    # test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Evaluate the model
    # report = evaluate_model(model, test_loader)
    
    # Example prediction (uncomment when you have a trained model)
    # _, val_transforms = get_transforms()
    # emotion, confidence, probs = predict_emotion(model, "path/to/test/image.jpg", val_transforms)
    # print(f"Predicted Emotion: {emotion} with {confidence:.2f}% confidence")
    
    print("Model setup complete! Uncomment the training sections when your dataset is ready.")

# Dataset preparation helper functions
def create_affectnet_csv(affectnet_dir, output_csv, emotion_filter=None):
    """
    Helper function to create CSV file from AffectNet dataset structure
    
    Args:
        affectnet_dir: Path to AffectNet dataset
        output_csv: Output CSV file path
        emotion_filter: List of emotions to include (e.g., ['drowsy', 'stress', 'anxiety', 'neutral'])
    """
    import glob
    
    data = []
    
    # Assuming AffectNet structure: affectnet_dir/emotion_name/image_files
    for emotion_dir in glob.glob(os.path.join(affectnet_dir, "*")):
        if os.path.isdir(emotion_dir):
            emotion_name = os.path.basename(emotion_dir).lower()
            
            if emotion_filter and emotion_name not in emotion_filter:
                continue
                
            for img_file in glob.glob(os.path.join(emotion_dir, "*.jpg")):
                relative_path = os.path.relpath(img_file, affectnet_dir)
                data.append([relative_path, emotion_name])
    
    df = pd.DataFrame(data, columns=['image_path', 'emotion'])
    df.to_csv(output_csv, index=False)
    print(f"Created CSV with {len(df)} samples at {output_csv}")

# Example usage for dataset preparation:
# create_affectnet_csv(
#     affectnet_dir="/path/to/affectnet/dataset",
#     output_csv="emotion_annotations.csv",
#     emotion_filter=['drowsy', 'stress', 'anxiety', 'neutral']
# )