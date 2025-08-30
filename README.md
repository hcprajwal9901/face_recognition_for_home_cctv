📹 CCTV Face Recognition System

An AI-powered real-time face recognition system for CCTV/IP cameras.
It detects, recognizes, and logs known/unknown faces with Telegram alerts and adjustable thresholds for accuracy.

✨ Features
  -🎥 Live CCTV/IP Camera Stream support
  -🧑‍🤝‍🧑 Multiple face detection & recognition
  -🔔 Telegram notifications (with snapshot image)
  -⚡ Optimized for 24/7 continuous run
  -⏱️ Cooldown system to avoid spam alerts
  -🎛️ Dynamic threshold tuning with keyboard:
  -⬆️ Increase sensitivity (UP arrow)
  -⬇️ Decrease sensitivity (DOWN arrow)
  -📝 Logs all detections in detections.log

🛠️ Installation
1. Clone the repository
    git clone https://github.com/YOUR_USERNAME/cctv-face-recognition.git
    cd cctv-face-recognition

2. Create virtual environment
    python -m venv .venv
    .\.venv\Scripts\activate  # On Windows

3. Install dependencies
    pip install -r requirements.txt

⚙️ Configuration
    1. Prepare .env file
    Create a .env file in the project root:

    # Camera settings
      CAMERA_URL=http://192.168.0.170:8080/video
    # Dlib models
      SHAPE_PREDICTOR=shape_predictor_68_face_landmarks.dat
      FACE_RECOGNITION_MODEL=dlib_face_recognition_resnet_model_v1.dat
    # Telegram bot credentials
      TELEGRAM_TOKEN=your_bot_token
      TELEGRAM_CHAT_ID=your_chat_id
    # Recognition threshold
      THRESHOLD=0.6

2. Train your encodings
    Place images of people inside a dataset/ folder, then run:
    python train.py
    This generates encodings.pkl with known faces.
▶️ Run the system
    python main.py
    Press q → exit
    Press UP/DOWN arrows → adjust threshold in real-time
    📜 Logs & Notifications
    ✅ Detections → stored in detections.log
    ✅ Alerts → sent to Telegram with name & confidence 
    📊 Fine-tuning
    Lower threshold → stricter recognition (less false positives, more "Unknown")
    Higher threshold → more tolerant (may accept wrong matches)
    Default = 0.6

🚀 Roadmap
     Web dashboard with live feed + history
     Face enrollment from Telegram bot
     Docker support for easy deployment
     Multi-camera support

    
