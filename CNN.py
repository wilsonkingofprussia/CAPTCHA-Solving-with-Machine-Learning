"""
dataset at:
https://cometmail-my.sharepoint.com/:u:/g/personal/wdl190000_utdallas_edu/EcBewvDN5K9LpxlvOr1o3SgBaFTTLeLbxWwOqp42-Us6oQ?e=9bWFiL
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

# constants
from utilities import MAX_LENGTH, NUM_CLASSES, PCA_COMPONENTS, CHAR_MAP, IDX_MAP
DEVICE = torch.device('cpu')
IMAGE_HEIGHT = 80
IMAGE_WIDTH = 300
MAX_LENGTH = 6
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 25

class CaptchaDataset(Dataset):
    def __init__(self, root_dir, transform=None, filenames=None):
        self.root_dir = root_dir
        self.transform = transform
        
        if filenames is None:
            # load all image files from directory
            self.file_list = [f for f in os.listdir(root_dir) if f.endswith('.png') or f.endswith('.jpg')]
        else:
            # use provided filenames
            self.file_list = filenames
        
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        img_name = self.file_list[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # return a blank image
            image = Image.new('RGB', (IMAGE_WIDTH, IMAGE_HEIGHT), color='white')
        
        # extract label from filename without extension
        label_text = os.path.splitext(img_name)[0]
        
        # convert label to tensor
        label = torch.zeros(MAX_LENGTH, dtype=torch.long)
        for i, char in enumerate(label_text):
            if i < MAX_LENGTH:
                label[i] = CHAR_MAP.get(char, 0) # default to blank
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

class CaptchaCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, max_length=MAX_LENGTH):
        super(CaptchaCNN, self).__init__()

        import timm
        
        # base model - MobileNetV3-small
        self.base_model = timm.create_model('mobilenetv3_small_100', pretrained=True)
        
        # get feature dimension from base model
        self.feature_dim = self.base_model.classifier.in_features
        
        # remove the classifier to put a custom one on
        self.base_model.classifier = nn.Identity()
        self.base_model.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # custom classifier heads - one for each character
        self.classifier_heads = nn.ModuleList([
            nn.Linear(self.feature_dim, num_classes) for _ in range(max_length)
        ])
        
    def forward(self, x):
        # extract features from the base model
        features = self.base_model(x)
        
        # apply each classifier head
        outputs = [head(features) for head in self.classifier_heads]
        
        return outputs, features
    
    def extract_features(self, x): # from the frozen base model
        with torch.no_grad(): # no gradients computed
            return self.base_model(x)

def get_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def create_data_loaders(train_dir, val_dir, test_dir, batch_size=BATCH_SIZE, num_workers=4):
    transform = get_transforms()
    
    # create datasets
    train_dataset = CaptchaDataset(root_dir=train_dir, transform=transform)
    val_dataset = CaptchaDataset(root_dir=val_dir, transform=transform)
    test_dataset = CaptchaDataset(root_dir=test_dir, transform=transform)
    
    # create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset

def load_cnn_model(model_path):
    model = CaptchaCNN().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

def load_feature_data(filepath):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    features = data['features']
    labels = data['labels']
    filenames = data['filenames']
    
    return features, labels, filenames

def train_epoch(model, dataloader, criterion, optimizer, epoch, num_epochs):
    model.train()
    running_loss = 0.0
    correct_chars = 0
    total_chars = 0
    correct_sequences = 0
    total_sequences = 0
    
    start_time = time.time()
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{num_epochs}")
    
    for batch_idx, (images, targets) in pbar:
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)
        
        # forward pass
        outputs, _ = model(images)
        
        # calculate loss for each position
        loss = 0
        for i, output in enumerate(outputs):
            loss += criterion(output, targets[:, i])
        
        # backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # calculate accuracy
        predicted_indices = [output.argmax(dim=1) for output in outputs]
        
        # check both character and sequence accuracy
        sequences_match = torch.ones(targets.size(0), dtype=torch.bool).to(DEVICE)
        for i in range(MAX_LENGTH):
            correct_char = (predicted_indices[i] == targets[:, i])
            correct_chars += correct_char.sum().item()
            sequences_match = sequences_match & correct_char
        
        correct_sequences += sequences_match.sum().item()
        total_sequences += targets.size(0)
        total_chars += targets.size(0) * MAX_LENGTH
        
        char_accuracy = correct_chars / total_chars
        seq_accuracy = correct_sequences / total_sequences
        
        pbar.set_postfix({
            'loss': running_loss / (batch_idx + 1), 
            'char_acc': char_accuracy,
            'seq_acc': seq_accuracy
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_char_accuracy = correct_chars / total_chars
    epoch_seq_accuracy = correct_sequences / total_sequences
    epoch_time = time.time() - start_time
    
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}, Char Acc: {epoch_char_accuracy:.4f}, Seq Acc: {epoch_seq_accuracy:.4f}, Time: {epoch_time:.2f}s")
    
    return epoch_loss, epoch_char_accuracy, epoch_seq_accuracy

def evaluate(model, dataloader, criterion=None):
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    sequence_correct = 0
    total_sequences = 0
    
    all_predictions = [[] for _ in range(MAX_LENGTH)]
    all_probabilities = [[] for _ in range(MAX_LENGTH)]
    all_targets = [[] for _ in range(MAX_LENGTH)]
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Evaluating"):
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            
            # forward pass
            if hasattr(model, 'extract_features'):
                outputs, _ = model(images)
            else:
                outputs = model(images)
            
            # calculate loss
            if criterion is not None:
                loss = 0
                for i, output in enumerate(outputs):
                    loss += criterion(output, targets[:, i])
                running_loss += loss.item()
            
            # calculate character accuracy
            predicted_indices = [output.argmax(dim=1) for output in outputs]
            
            # store predictions and targets for metrics
            for pos, output in enumerate(outputs):
                # predictions
                _, preds = torch.max(output, 1)
                all_predictions[pos].extend(preds.cpu().numpy())
                
                # probabilities
                probs = torch.nn.functional.softmax(output, dim=1)
                all_probabilities[pos].extend(probs.cpu().numpy())
                
                # targets
                all_targets[pos].extend(targets[:, pos].cpu().numpy())
            
            # check sequence accuracy
            sequences_match = torch.ones(targets.size(0), dtype=torch.bool).to(DEVICE)
            for i in range(MAX_LENGTH):
                correct_char = (predicted_indices[i] == targets[:, i])
                correct_predictions += correct_char.sum().item()
                sequences_match = sequences_match & correct_char
            
            sequence_correct += sequences_match.sum().item()
            total_sequences += targets.size(0)
            total_predictions += targets.size(0) * MAX_LENGTH
    
    # convert to numpy arrays
    all_predictions = [np.array(preds) for preds in all_predictions]
    all_probabilities = [np.array(probs) for probs in all_probabilities]
    all_targets = [np.array(targets) for targets in all_targets]
    
    # calculate metrics
    results = {
        'char_accuracy': correct_predictions / total_predictions,
        'sequence_accuracy': sequence_correct / total_sequences,
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'targets': all_targets
    }
    
    if criterion is not None:
        results['loss'] = running_loss / len(dataloader)
        print(f"Evaluation - Loss: {results['loss']:.4f}, Character Accuracy: {results['char_accuracy']:.4f}, Sequence Accuracy: {results['sequence_accuracy']:.4f}")
    else:
        print(f"Evaluation - Character Accuracy: {results['char_accuracy']:.4f}, Sequence Accuracy: {results['sequence_accuracy']:.4f}")
    
    return results

def extract_features(model, data_loaders, datasets, output_prefix="captcha"):
    # set model to evaluation mode
    model.eval()
    
    # freeze base model so weights aren't updated
    for param in model.base_model.parameters():
        param.requires_grad = False
    
    datasets_to_process = {
        'test': (data_loaders[2], datasets[5]),
        'val': (data_loaders[1], datasets[4]), 
        'train': (data_loaders[0], datasets[3])
    }
    
    for set_name, (data_loader, dataset) in datasets_to_process.items():
        # extract features
        features = []
        labels = []
        filenames = []
        
        with torch.no_grad():
            for i, (images, targets) in enumerate(tqdm(data_loader, desc=f"Extracting {set_name} features")):
                images = images.to(DEVICE)
                extracted_features = model.extract_features(images)
                
                features.append(extracted_features.cpu().numpy())
                labels.append(targets.cpu().numpy())
                
                # get filenames (labels) for this batch
                start_idx = i * data_loader.batch_size
                end_idx = min((i + 1) * data_loader.batch_size, len(dataset))
                batch_filenames = [dataset.file_list[j] for j in range(start_idx, end_idx)]
                filenames.extend(batch_filenames)
        
        # concatenate all features and labels
        if features:
            features = np.vstack(features)
            labels = np.vstack(labels)
            
            # save features
            feature_data = {
                'features': features,
                'labels': labels,
                'filenames': filenames
            }
            
            output_filename = f"{output_prefix}_{set_name}_features_finetuned.pkl"
            with open(output_filename, 'wb') as f:
                pickle.dump(feature_data, f)
            
    print("Features extracted and saved")

def plot_training_history(train_losses, train_char_accuracies, train_seq_accuracies, 
                          val_losses, val_char_accuracies, val_sequence_accuracies):
    plt.figure(figsize=(15, 10))
    
    # character accuracy
    plt.subplot(2, 2, 1)
    plt.plot(train_char_accuracies, label='Train Char Accuracy')
    plt.plot(val_char_accuracies, label='Validation Char Accuracy')
    plt.title('Character Accuracy Across Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # sequence accuracy
    plt.subplot(2, 2, 2)
    plt.plot(train_seq_accuracies, label='Train Sequence Accuracy')
    plt.plot(val_sequence_accuracies, label='Validation Sequence Accuracy')
    plt.title('Sequence Accuracy Across Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # loss
    plt.subplot(2, 2, 3)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Loss Across Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png') 
    plt.show()

def setup_cpu_threads():
    num_threads = min(os.cpu_count() - 2, 8)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    print(f"Using {torch.get_num_threads()} CPU threads for PyTorch")
    return num_threads

def main():
    # CPU threads
    num_threads = setup_cpu_threads()
    
    # dataset paths
    train_dir = 'dataset/train'
    val_dir = 'dataset/validation'
    test_dir = 'dataset/test'
    
    # data loaders and datasets
    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = create_data_loaders(
        train_dir, val_dir, test_dir, 
        batch_size=BATCH_SIZE, 
        num_workers=min(4, num_threads - 2)
    )
    
    # initialize model
    model = CaptchaCNN().to(DEVICE)
    
    # loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_accuracy = 0.0
    best_model_path = 'best_captcha_model.pth'
    
    # lists to store metrics for plotting
    train_losses = []
    train_char_accuracies = []
    train_seq_accuracies = []
    val_losses = []
    val_char_accuracies = []
    val_sequence_accuracies = []
    
    # training loop
    for epoch in range(NUM_EPOCHS):
        # train on training set
        train_loss, train_char_accuracy, train_seq_accuracy = train_epoch(
            model, train_loader, criterion, optimizer, epoch, NUM_EPOCHS
        )
        train_losses.append(train_loss)
        train_char_accuracies.append(train_char_accuracy)
        train_seq_accuracies.append(train_seq_accuracy)
        
        # evaluate on validation set
        val_results = evaluate(model, val_loader, criterion)
        val_loss = val_results['loss']
        val_char_accuracy = val_results['char_accuracy']
        val_sequence_accuracy = val_results['sequence_accuracy']
        
        val_losses.append(val_loss)
        val_char_accuracies.append(val_char_accuracy)
        val_sequence_accuracies.append(val_sequence_accuracy)
        
        # update learning rate based on validation loss
        scheduler.step(val_loss)
        
        # save model based if it has best validation performance
        if val_sequence_accuracy > best_accuracy:
            best_accuracy = val_sequence_accuracy
            print(f"Saving best model with validation sequence accuracy: {best_accuracy:.4f}")
            torch.save(model.state_dict(), best_model_path)
    
    print(f"Training finished. Best validation sequence accuracy: {best_accuracy:.4f}")
    
    # plot training history
    plot_training_history(
        train_losses, train_char_accuracies, train_seq_accuracies,
        val_losses, val_char_accuracies, val_sequence_accuracies
    )
    
    # final evaluation on the test set
    model = load_cnn_model(best_model_path)
    
    test_results = evaluate(model, test_loader, criterion)
    test_char_accuracy = test_results['char_accuracy']
    test_sequence_accuracy = test_results['sequence_accuracy']
    
    print(f"Final Test Results - Character Accuracy: {test_char_accuracy:.4f}, Sequence Accuracy: {test_sequence_accuracy:.4f}")
    
    # extract features using the trained model with frozen weights
    print("Extracting features:")
    data_loaders = [train_loader, val_loader, test_loader]
    datasets = [None, None, None, train_dataset, val_dataset, test_dataset]
    extract_features(model, data_loaders, datasets, output_prefix="captcha")

if __name__ == "__main__":
    main()