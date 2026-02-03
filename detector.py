import os
import cv2
import torch
from torchvision import transforms

# ------------------ IMPORT MODEL ------------------
# Make sure this matches the class used for training video_model_improved.pth
from models.video_model import VideoDeepFakeDetector  

# ------------------ DEVICE & MODEL ------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VideoDeepFakeDetector().to(device)

# Load weights safely
model_path = 'models/video_model_improved.pth'
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"[INFO] Loaded model from {model_path}")
else:
    print(f"[ERROR] Model not found at {model_path}. Please add it before running.")
    exit()

model.eval()

# ------------------ TRANSFORMS ------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# ------------------ VIDEO PREDICTION ------------------
def predict_video(video_path, frames_per_video=16):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return "Unknown"

    import random
    indices = sorted(random.sample(range(total_frames), min(frames_per_video, total_frames)))
    count = 0
    frame_idx = 0
    ret = True

    while ret and count < len(indices):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx == indices[count]:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = transform(frame)
            frames.append(frame)
            count += 1
        frame_idx += 1

    cap.release()

    if len(frames) == 0:
        return "Unknown"

    frames = torch.stack(frames).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(frames)
        _, pred = torch.max(outputs.data, 1)
    return "Real" if pred.item() == 0 else "Fake"

# ------------------ TEST ALL VIDEOS ------------------
video_folder = "videos"
if not os.path.exists(video_folder):
    print(f"[ERROR] Video folder '{video_folder}' does not exist.")
else:
    for video_file in os.listdir(video_folder):
        if video_file.endswith(".mp4"):
            video_path = os.path.join(video_folder, video_file)
            result = predict_video(video_path)
            print(f"{video_file} --> {result}")
