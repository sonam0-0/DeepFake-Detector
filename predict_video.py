
import os
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from train_model import EfficientNetLSTM  

# ------------------ PATHS ------------------
video_file = input("Enter path to video: ")  
model_path = 'models/EfficientNetLSTM_model.pth'

# ------------------ TRANSFORM ------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# ------------------ PREDICTION FUNCTION ------------------
def predict_video(model, video_path, device, frames_per_clip=16, stride=8):
    model.eval()
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        return 0, 0.5  # default if cannot read

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = transform(frame)
        frames.append(frame)
    cap.release()

    if len(frames) < frames_per_clip:
        while len(frames) < frames_per_clip:
            frames.append(torch.zeros((3,224,224)))

    # sliding window clips
    clips = []
    for start in range(0, len(frames) - frames_per_clip + 1, stride):
        clip = torch.stack(frames[start:start+frames_per_clip])
        clips.append(clip)
    if len(clips) == 0:
        clips.append(torch.stack(frames[:frames_per_clip]))

    # predict and average
    all_preds = []
    with torch.no_grad():
        for clip in clips:
            clip = clip.unsqueeze(0).to(device)
            output = model(clip)
            prob = torch.softmax(output, dim=1)
            all_preds.append(prob)
    avg_pred = torch.mean(torch.stack(all_preds), dim=0)
    predicted_class = torch.argmax(avg_pred, dim=1).item()
    probability = avg_pred[0, predicted_class].item()
    return predicted_class, probability

# ------------------ LOAD MODEL ------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = EfficientNetLSTM().to(device)
model.load_state_dict(torch.load(model_path, map_location=device))

# ------------------ RUN PREDICTION ------------------
pred_class, prob = predict_video(model, video_file, device)
print(f"\nPredicted Class: {'Fake' if pred_class==1 else 'Real'}")
print(f"Confidence: {prob*100:.2f}%\n")
