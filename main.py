import os
import torch
import torch.nn as nn
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from torchvision import models, transforms
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


os.makedirs('uploads', exist_ok=True)


# MODEL DEFINITION (Exactly matching training)
class DeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        # Use the same architecture as training
        self.backbone = models.mobilenet_v2(weights=None)
        # Replace classifier with the same structure as training
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 2)
        )
        
    def forward(self, x):
        return self.backbone(x)


# LOAD TRAINED MODEL

MODEL_PATH = "res_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

try:
    # Load the exact model architecture from training
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(1280, 2)
    )
    
    # Load the saved state dict
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    logger.info("✅ Model loaded successfully!")
    
except Exception as e:
    logger.error(f"❌ Error loading model: {e}")
    raise e


# FLASK APP

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB


# TRANSFORM (Same as validation transform in training)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# IMPROVED FRAME EXTRACTION

def extract_quality_frames(video_path, num_frames=16):
    """
    Extract high-quality frames with better sampling strategy
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if total_frames == 0:
        return []
    
    frames = []
    
    # Strategy 1: Get frames from different parts of the video
    segments = 4  # Divide video into 4 segments
    frames_per_segment = max(num_frames // segments, 1)
    
    for segment in range(segments):
        start_frame = int((segment / segments) * total_frames)
        end_frame = int(((segment + 1) / segments) * total_frames)
        
        # Sample frames from this segment
        segment_frames = min(frames_per_segment, end_frame - start_frame)
        if segment_frames <= 0:
            continue
            
        frame_indices = np.linspace(start_frame, end_frame - 1, segment_frames, dtype=int)
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Basic quality check - skip very dark or very bright frames
                brightness = np.mean(frame)
                if 20 < brightness < 230:  # Reasonable brightness range
                    frames.append(frame)
                
                if len(frames) >= num_frames:
                    break
    
    # If we don't have enough frames, add some from the middle
    if len(frames) < num_frames:
        middle_frame = total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    
    cap.release()
    return frames[:num_frames]  # Return only the requested number


# IMPROVED PREDICTION FUNCTION

def predict_video(video_path):
    try:
        logger.info(f"Processing video: {video_path}")
        
        # Extract quality frames
        frames = extract_quality_frames(video_path, num_frames=16)
        
        if len(frames) < 8:  # Minimum frames for reliable prediction
            return {
                'result': 'Insufficient video quality or too short',
                'confidence': 0.0,
                'frames_analyzed': len(frames),
                'reliable': False
            }
        
        # Process frames in batches for efficiency
        batch_size = 8
        all_predictions = []
        all_confidences = []
        
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i + batch_size]
            batch_tensors = []
            
            for frame in batch_frames:
                try:
                    tensor = transform(frame).unsqueeze(0).to(device)
                    batch_tensors.append(tensor)
                except Exception as e:
                    logger.warning(f"Frame transformation failed: {e}")
                    continue
            
            if not batch_tensors:
                continue
                
            # Batch processing
            batch = torch.cat(batch_tensors, 0)
            
            with torch.no_grad():
                outputs = model(batch)
                probabilities = torch.softmax(outputs, dim=1)
                confidences, predictions = torch.max(probabilities, 1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
        
        if not all_predictions:
            return {
                'result': 'No frames could be processed',
                'confidence': 0.0,
                'frames_analyzed': 0,
                'reliable': False
            }
        
        # Improved aggregation with confidence weighting
        real_votes = 0
        fake_votes = 0
        total_confidence = 0
        
        for pred, conf in zip(all_predictions, all_confidences):
            if pred == 0:  # Real
                real_votes += conf  # Weight by confidence
            else:  # Fake
                fake_votes += conf
            total_confidence += conf
        
        avg_confidence = total_confidence / len(all_confidences)
        
        # Determine result with confidence threshold
        confidence_threshold = 0.6
        
        if avg_confidence < confidence_threshold:
            return {
                'result': 'Low confidence - video quality may be poor',
                'confidence': avg_confidence,
                'frames_analyzed': len(all_predictions),
                'reliable': False
            }
        
        if real_votes > fake_votes:
            result_type = "Real Video"
            final_confidence = real_votes / (real_votes + fake_votes)
        else:
            result_type = "Fake Video"
            final_confidence = fake_votes / (real_votes + fake_votes)
        
        # Confidence levels
        if final_confidence < 0.7:
            confidence_level = "Medium confidence"
            reliable = False
        elif final_confidence < 0.85:
            confidence_level = "High confidence"
            reliable = True
        else:
            confidence_level = "Very high confidence"
            reliable = True
        
        return {
            'result': f"{result_type} ({confidence_level}: {final_confidence:.2f})",
            'confidence': final_confidence,
            'frames_analyzed': len(all_predictions),
            'reliable': reliable,
            'raw_predictions': all_predictions,
            'raw_confidences': all_confidences
        }
        
    except Exception as e:
        logger.error(f"Error in predict_video: {e}")
        return {
            'result': f'Error processing video: {str(e)}',
            'confidence': 0.0,
            'frames_analyzed': 0,
            'reliable': False
        }

# SINGLE IMAGE PREDICTION

def predict_image(image_path):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return "Could not read image file"
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(image_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)
        
        result = "Real" if predicted.item() == 0 else "Fake"
        conf = confidence.item()
        
        if conf < 0.6:
            confidence_level = "Low confidence"
        elif conf < 0.8:
            confidence_level = "Medium confidence"
        else:
            confidence_level = "High confidence"
        
        return f"{result} Image ({confidence_level}: {conf:.2f})"
        
    except Exception as e:
        return f"Error processing image: {str(e)}"


# ROUTES

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    # Check file extension
    filename = secure_filename(file.filename)
    file_ext = os.path.splitext(filename)[1].lower()
    
    allowed_video = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
    allowed_image = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    if file_ext not in allowed_video and file_ext not in allowed_image:
        return jsonify({'error': 'Upload a valid video or image file!'})

    filepath = os.path.join('uploads', filename)
    
    try:
        file.save(filepath)
        
        if file_ext in allowed_video:
            result_data = predict_video(filepath)
            
            # Add additional info for the response
            response = {
                'result': result_data['result'],
                'confidence': float(result_data['confidence']),
                'frames_analyzed': result_data['frames_analyzed'],
                'reliable': result_data['reliable']
            }
            
            # Log the prediction for debugging
            logger.info(f"Prediction result: {result_data['result']}")
            
        else:
            result = predict_image(filepath)
            response = {'result': result}
            
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)
            
        return jsonify(response)
        
    except Exception as e:
        # Clean up on error
        if os.path.exists(filepath):
            os.remove(filepath)
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)})

@app.route('/test_model')
def test_model():
    """Test endpoint to verify model is working"""
    try:
        # Create a proper test image
        test_image = np.ones((224, 224, 3), dtype=np.uint8) * 128
        test_tensor = transform(test_image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(test_tensor)
            probs = torch.softmax(output, dim=1)
        
        return jsonify({
            'status': 'Model is working!',
            'output_shape': list(output.shape),
            'probabilities': probs.cpu().numpy().tolist(),
            'device': str(device)
        })
    except Exception as e:
        return jsonify({'error': f'Model test failed: {str(e)}'})

@app.route('/model_info')
def model_info():
    """Endpoint to get model information"""
    total_params = sum(p.numel() for p in model.parameters())
    return jsonify({
        'model_architecture': 'MobileNetV2',
        'total_parameters': total_params,
        'device': str(device),
        'classifier': str(model.classifier)
    })

# RUN SERVER

if __name__ == '__main__':
    print("🚀 Starting Deepfake Detection Server...")
    print(f"📁 Model path: {MODEL_PATH}")
    print(f"⚡ Device: {device}")
    print("🔧 Model architecture: MobileNetV2")
    print("🌐 Server running on http://localhost:5001")
    print("📊 Test endpoint: http://localhost:5001/test_model")
    app.run(debug=True, host='0.0.0.0', port=5001)