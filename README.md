This project is a state-of-the-art Deep Learning system that can automatically detect deepfake videos with high accuracy.
It is trained on the UDFD dataset and achieves 89% accuracy using a MobileNet-based model, making it fast and lightweight — suitable even for real-time video detection.
Deepfakes are a rising threat in media and online platforms. This project aims to provide a reliable and efficient tool to detect manipulated videos.

Key Features
✅ Detects deepfake videos with 89% accuracy
✅ Lightweight MobileNet model for fast inference
✅ Supports MP4 and other video formats
✅ Easy to use: just input a video and get Real/Fake prediction
✅ Built-in preprocessing: frame extraction and face detection


Technologies & Tools
Python
OpenCV for video and frame processing
TensorFlow / Keras for deep learning
MobileNet CNN for efficient deepfake detection
NumPy, Pandas for data handlingHow It Works


Video is split into frames using OpenCV.
Each frame is preprocessed (resized, normalized).
Frames are passed through a MobileNet-based deepfake detection model.
Each frame is classified as Real or Fake.
Final video classification is based on majority vote of frames.

Dataset
Trained on UADFV (User-Generated DeepFake Dataset)
Frames extracted from videos and preprocessed for training

Results
Accuracy: 89% on test set
Lightweight model: MobileNet allows faster predictions
Confusion matrix, precision, recall, and F1-score included

Future Enhancements
Real-time webcam detection
Multi-modal detection (audio + video)
Improved model accuracy with larger datasets
