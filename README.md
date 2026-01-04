# Smart Board using Hand Tracking

This project implements a virtual smart board where users can
write on the screen using hand gestures.

## 🔍 How It Works
- Uses MediaPipe Hands to detect hand landmarks
- Tracks index finger tip position
- Draws trajectory on a virtual canvas
- Supports gesture-based drawing and clearing

## 🛠 Technologies Used
- Python
- OpenCV
- MediaPipe
- NumPy

## ✋ Gestures
- Index finger up → Draw
- Index + Middle finger up → Pause drawing
- Closed fist → Clear board

## ▶️ How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
