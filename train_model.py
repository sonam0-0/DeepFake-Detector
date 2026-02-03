import os
import cv2
import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim

from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm



# FRAME EXTRACTION (20 frames only)

def extract_frames(video_path, max_frames=20):
    frames = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        return frames

    interval = max(total_frames // max_frames, 1)
    current = 0

    for _ in range(max_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, current)
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        current += interval

    cap.release()
    return frames



# DATASET CLASS

class DeepfakeFramesDataset(Dataset):
    def __init__(self, frame_paths, labels, transform=None):
        self.frame_paths = frame_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.frame_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.frame_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(self.labels[idx], dtype=torch.long)



# PATHS

real_path = '/Users/sonamyadav/Downloads/UADFV/real'
fake_path = '/Users/sonamyadav/Downloads/UADFV/fake'
model_save_path = 'res1_model.pth'

real_videos = [f for f in os.listdir(real_path) if f.endswith(".mp4")]
fake_videos = [f for f in os.listdir(fake_path) if f.endswith(".mp4")]

train_real, val_real = train_test_split(real_videos, test_size=0.2, random_state=42)
train_fake, val_fake = train_test_split(fake_videos, test_size=0.2, random_state=42)

os.makedirs("frames/train/real", exist_ok=True)
os.makedirs("frames/train/fake", exist_ok=True)
os.makedirs("frames/val/real", exist_ok=True)
os.makedirs("frames/val/fake", exist_ok=True)

train_paths, train_labels = [], []
val_paths, val_labels = [], []


# EXTRACT TRAIN FRAMES

print("Extracting TRAIN frames...")
for vid in tqdm(train_real):
    frames = extract_frames(os.path.join(real_path, vid))
    for i, f in enumerate(frames):
        fp = f"frames/train/real/{vid}_{i}.jpg"
        cv2.imwrite(fp, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        train_paths.append(fp)
        train_labels.append(0)

for vid in tqdm(train_fake):
    frames = extract_frames(os.path.join(fake_path, vid))
    for i, f in enumerate(frames):
        fp = f"frames/train/fake/{vid}_{i}.jpg"
        cv2.imwrite(fp, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        train_paths.append(fp)
        train_labels.append(1)



# EXTRACT VALIDATION FRAMES

print("Extracting VALIDATION frames...")
for vid in tqdm(val_real):
    frames = extract_frames(os.path.join(real_path, vid))
    for i, f in enumerate(frames):
        fp = f"frames/val/real/{vid}_{i}.jpg"
        cv2.imwrite(fp, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        val_paths.append(fp)
        val_labels.append(0)

for vid in tqdm(val_fake):
    frames = extract_frames(os.path.join(fake_path, vid))
    for i, f in enumerate(frames):
        fp = f"frames/val/fake/{vid}_{i}.jpg"
        cv2.imwrite(fp, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        val_paths.append(fp)
        val_labels.append(1)



# TRANSFORMS

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# DATA LOADERS

train_ds = DeepfakeFramesDataset(train_paths, train_labels, train_transform)
val_ds = DeepfakeFramesDataset(val_paths, val_labels, val_transform)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)


# MODEL

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.mobilenet_v2(weights="IMAGENET1K_V1")

# Add Dropout + Classifier
model.classifier = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(1280, 2)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)


# TRAIN WITH EARLY STOPPING

def train(epochs=10, patience=3):
    best_acc = 0
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        correct = total = 0

        for imgs, labels in tqdm(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            _, pred = torch.max(out, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        train_acc = 100 * correct / total
        print(f"Epoch {epoch+1} — Train Acc: {train_acc:.2f}%")

        # validation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                _, pred = torch.max(out, 1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)

        val_acc = 100 * correct / total
        print(f"Validation Acc: {val_acc:.2f}%\n")

        # Early stopping
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break


# Start training
train(epochs=10, patience=3)
print(f" Best model saved to {model_save_path}")
