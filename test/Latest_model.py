import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import os
from pathlib import Path
from datetime import datetime
import numpy as np

class AffectnetDataHandler(Dataset):
    def __init__(self, image_dir, labels_dir, transform=None):
        self.image_dir = image_dir
        self.labels_dir = labels_dir
        self.transform = transform
        
        self.images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            self.images.extend(Path(self.image_dir).glob(ext))
            
        self.valid_data = []
        for images_path in self.images:
            image_name = images_path.name
            images_name = image_name.split(".")[0]
            labels_path = os.path.join(labels_dir, f"{images_name}.txt")
            if os.path.exists(labels_path):
                self.valid_data.append((str(images_path), str(labels_path)))
                
    def __len__(self):
        return len(self.valid_data)
    
    def __getitem__(self, idx):
        img_path, label_path = self.valid_data[idx]
        image = Image.open(img_path).convert('RGB')
        try:
            with open(label_path, 'r') as file:
                line = file.readline().strip()
                if line:
                    parts = line.split()
                    affectnet_class = int(parts[0])
                    label = affectnet_class
                else:
                    label = 3
        except Exception as e:
            print(f"Sorry this File doesn't Exists {label_path}")
            label = 3
            
        if self.transform:
            image = self.transform(image)
        return image, label

def get_transforms():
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def AffectnetLoader(train_img_dir, train_lables_dir, val_img_dir, val_lables_dir, 
                   test_img_dir, test_lables_dir, batch_size=32):
    train_transform, val_transforms = get_transforms()
    train_dataset = AffectnetDataHandler(image_dir=train_img_dir, labels_dir=train_lables_dir, transform=train_transform)
    val_dataset = AffectnetDataHandler(image_dir=val_img_dir, labels_dir=val_lables_dir, transform=val_transforms)
    test_dataset = AffectnetDataHandler(image_dir=test_img_dir, labels_dir=test_lables_dir, transform=val_transforms)
    
    train_loader = DataLoader(train_dataset, num_workers=2, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, num_workers=2, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, num_workers=2, batch_size=batch_size, shuffle=False)
    
    print(f"Training Samples: {len(train_dataset)}")
    print(f"Validation Samples: {len(val_dataset)}")
    print(f"Test Samples: {len(test_dataset)}")
    print(f"Device Using: {device}")
    
    return train_loader, val_loader, test_loader

class EmotionResNetModel(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.resnet_model = models.resnet18(pretrained=True)
        num_features = self.resnet_model.fc.in_features
        self.resnet_model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet_model(x)

class Trainer:
    def __init__(self, train_loader, val_loader, test_loader, num_epochs, 
                 model: EmotionResNetModel, learn_rate=0.001, save_model="Emotion.pt"):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.model = model.to(device)
        self.num_epochs = num_epochs
        self.optimizer = Adam(self.model.parameters(), lr=learn_rate, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=2, factor=0.1
        )
        self.device = device
        self.loss_fn = nn.CrossEntropyLoss()
        self.save_model_path = save_model
        
        # TensorBoard setup
        log_path = r"D:\python\AI-Emotion-detector\Backend\log"
        time_stamps = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        log_dir = os.path.join(log_path, f"EmotionModel/run_{time_stamps}")
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # Tracking variables
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.best_val_loss = float('inf')
        
    def calculate_accuracy(self, outputs, labels):
        """Calculate accuracy for a batch"""
        _, predicted = torch.max(outputs.data, 1)
        total = labels.size(0)
        correct = (predicted == labels).sum().item()
        return 100.0 * correct / total
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        running_accuracy = 0.0
        num_batches = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.loss_fn(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            running_loss += loss.item()
            batch_accuracy = self.calculate_accuracy(outputs, labels)
            running_accuracy += batch_accuracy
            num_batches += 1
            
            # Log batch-level metrics to TensorBoard
            global_step = len(self.train_loader) * (len(self.train_losses)) + batch_idx
            self.writer.add_scalar('Training/Batch_Loss', loss.item(), global_step)
            self.writer.add_scalar('Training/Batch_Accuracy', batch_accuracy, global_step)
        
        epoch_loss = running_loss / num_batches
        epoch_accuracy = running_accuracy / num_batches
        
        return epoch_loss, epoch_accuracy
    
    def evaluate(self, data_loader, phase="val"):
        """Evaluate model on validation or test set"""
        self.model.eval()
        running_loss = 0.0
        running_accuracy = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                
                running_loss += loss.item()
                running_accuracy += self.calculate_accuracy(outputs, labels)
                num_batches += 1
        
        epoch_loss = running_loss / num_batches
        epoch_accuracy = running_accuracy / num_batches
        
        return epoch_loss, epoch_accuracy
    
    def save_best_model(self, val_loss, epoch):
        """Save model if validation loss improved"""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_loss': val_loss,
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'train_accuracies': self.train_accuracies,
                'val_accuracies': self.val_accuracies
            }, self.save_model_path)
            print(f"New best model saved with validation loss: {val_loss:.4f}")
            return True
        return False
    
    def train(self):
        """Main training loop"""
        print("Starting Training...")
        print(f"Total Epochs: {self.num_epochs}")
        print(f"Device: {self.device}")
        print("-" * 50)
        
        for epoch in range(self.num_epochs):
            # Training phase
            train_loss, train_accuracy = self.train_epoch()
            
            # Validation phase
            val_loss, val_accuracy = self.evaluate(self.val_loader, phase="val")
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_accuracy)
            self.val_accuracies.append(val_accuracy)
            
            # Log to TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_accuracy, epoch)
            self.writer.add_scalar('Accuracy/Validation', val_accuracy, epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Save best model
            is_best = self.save_best_model(val_loss, epoch)
            
            # Print epoch results
            print(f"Epoch [{epoch+1}/{self.num_epochs}]")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%")
            if is_best:
                print("★ New best model!")
            print("-" * 50)
        
        # Final evaluation on test set
        print("Evaluating on Test Set...")
        test_loss, test_accuracy = self.evaluate(self.test_loader, phase="test")
        
        # Log test results
        self.writer.add_scalar('Test/Loss', test_loss, 0)
        self.writer.add_scalar('Test/Accuracy', test_accuracy, 0)
        
        print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%")
        
        # Log final summary
        total_train_loss = sum(self.train_losses)
        total_val_loss = sum(self.val_losses)
        
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Total Training Loss: {total_train_loss:.4f}")
        print(f"Total Validation Loss: {total_val_loss:.4f}")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"Final Train Accuracy: {self.train_accuracies[-1]:.2f}%")
        print(f"Final Validation Accuracy: {self.val_accuracies[-1]:.2f}%")
        print(f"Test Accuracy: {test_accuracy:.2f}%")
        print(f"Model saved as: {self.save_model_path}")
        print("="*60)
        
        # Close TensorBoard writer
        self.writer.close()
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'best_val_loss': self.best_val_loss
        }

def LossGraphBuilder(trainer_results):
    """
    Create and display loss/accuracy graphs
    This function can be called after training to visualize results
    """
    import matplotlib.pyplot as plt
    
    epochs = range(1, len(trainer_results['train_losses']) + 1)
    
    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot training and validation loss
    ax1.plot(epochs, trainer_results['train_losses'], 'b-', label='Training Loss')
    ax1.plot(epochs, trainer_results['val_losses'], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot training and validation accuracy
    ax2.plot(epochs, trainer_results['train_accuracies'], 'b-', label='Training Accuracy')
    ax2.plot(epochs, trainer_results['val_accuracies'], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    # Plot total loss per epoch
    ax3.bar(epochs, trainer_results['train_losses'], alpha=0.7, label='Training Loss')
    ax3.bar(epochs, trainer_results['val_losses'], alpha=0.7, label='Validation Loss')
    ax3.set_title('Loss Per Epoch')
    ax3.set_xlabel('Epochs')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True)
    
    # Summary metrics
    summary_text = f"""
    Best Validation Loss: {trainer_results['best_val_loss']:.4f}
    Final Train Accuracy: {trainer_results['train_accuracies'][-1]:.2f}%
    Final Val Accuracy: {trainer_results['val_accuracies'][-1]:.2f}%
    Test Accuracy: {trainer_results['test_accuracy']:.2f}%
    """
    ax4.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center')
    ax4.set_title('Training Summary')
    ax4.axis('off')
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# Example usage:
if __name__ == "__main__":
    # Initialize data loaders
    train_loader, val_loader, test_loader = AffectnetLoader(
        train_img_dir="path/to/train/images",
        train_lables_dir="path/to/train/labels", 
        val_img_dir="path/to/val/images",
        val_lables_dir="path/to/val/labels",
        test_img_dir="path/to/test/images", 
        test_lables_dir="path/to/test/labels",
        batch_size=32
    )
    
    # Initialize model
    model = EmotionResNetModel(num_classes=8)
    
    # Initialize trainer
    trainer = Trainer(
        train_loader=train_loader,
        val_loader=val_loader, 
        test_loader=test_loader,
        num_epochs=50,
        model=model,
        learn_rate=0.001,
        save_model="best_emotion_model.pt"
    )
    
    # Start training
    results = trainer.train()
    
    # Generate graphs
    LossGraphBuilder(results)
    
    print("\nTo view TensorBoard:")
    print("tensorboard --logdir=D:/python/AI-Emotion-detector/Backend/log/EmotionModel")