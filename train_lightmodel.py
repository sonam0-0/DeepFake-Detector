import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random

# --- Paths ---
real_path = '/Users/sonamyadav/Downloads/UADFV/real'
fake_path = '/Users/sonamyadav/Downloads/UADFV/fake'
model_save_path = 'models/EfficientNetLSTM_model.pth'

# --- Dataset ---
class VideoDataset(Dataset):x
    def __init__(self, real_dir, fake_dir, transform=None, frames_per_video=16):
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.video_paths = []
        self.labels = []

        # Real videos = label 0
        for f in os.listdir(real_dir):
            if f.endswith('.mp4'):
                self.video_paths.append(os.path.join(real_dir, f))
                self.labels.append(0)

        # Fake videos = label 1
        for f in os.listdir(fake_dir):
            if f.endswith('.mp4'):
                self.video_paths.append(os.path.join(fake_dir, f))
                self.labels.append(1)

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        cap = cv2.VideoCapture(video_path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            cap.release()
            return torch.zeros((self.frames_per_video, 3, 128, 128)), torch.tensor(self.labels[idx])

        indices = sorted(random.sample(range(total_frames), min(self.frames_per_video, total_frames)))
        count = 0
        frame_idx = 0
        ret = True
        while ret and count < len(indices):
            ret, frame = cap.read()
            if frame_idx == indices[count]:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.transform:
                    frame = self.transform(frame)
                frames.append(frame)
                count += 1
            frame_idx += 1
        cap.release()
        frames = torch.stack(frames)
        label = torch.tensor(self.labels[idx])
        return frames, label

# --- Transform ---
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

# --- DataLoader ---
dataset = VideoDataset(real_path, fake_path, transform=transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

# --- Model ---
class Simple3DCNN(nn.Module):
    def __init__(self):
        super(Simple3DCNN, self).__init__()
        self.conv1 = nn.Conv3d(3, 8, kernel_size=(3,3,3), padding=1)
        self.pool = nn.MaxPool3d((1,2,2))
        self.conv2 = nn.Conv3d(8,16, kernel_size=(3,3,3), padding=1)
        self.fc1 = nn.Linear(16*16*32*32, 64)
        self.fc2 = nn.Linear(64, 2)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = x.permute(0,2,1,3,4)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# --- Training ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Simple3DCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 15
for epoch in range(epochs):
    model.train()
    running_loss = 0
    for videos, labels in train_loader:
        videos, labels = videos.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for videos, labels in val_loader:
            videos, labels = videos.to(device), labels.to(device)
            outputs = model(videos)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Validation Accuracy: {100*correct/total:.2f}%")

torch.save(model.state_dict(), model_save_path)
print(f"✅ Model saved to {model_save_path}")
