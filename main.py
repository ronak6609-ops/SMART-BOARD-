import cv2
import numpy as np
import mediapipe as mp
import os
from collections import deque

# -----------------------------
# MediaPipe Setup (Optimized)
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
    model_complexity=0  # Faster processing
)

# -----------------------------
# OpenCV Setup - FULLSCREEN
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce lag

canvas = None
prev_x, prev_y = 0, 0

# Drawing settings
draw_color = (255, 0, 255)   # Default: Purple
brush_thickness = 8

# Save counter
save_count = 1

# Smoothing system
SMOOTHING_WINDOW = 5
x_buffer = deque(maxlen=SMOOTHING_WINDOW)
y_buffer = deque(maxlen=SMOOTHING_WINDOW)

# Frame skip for better performance
frame_count = 0
PROCESS_EVERY_N_FRAMES = 1  # Process every frame, but skip drawing operations

# -----------------------------
# Helper: Smooth Coordinates
# -----------------------------
def smooth_coordinates(x, y):
    """Apply moving average smoothing"""
    x_buffer.append(x)
    y_buffer.append(y)
    
    smooth_x = int(np.mean(x_buffer))
    smooth_y = int(np.mean(y_buffer))
    
    return smooth_x, smooth_y

# -----------------------------
# Helper: Finger Detection (Your Original Logic)
# -----------------------------
def fingers_up(hand_landmarks):
    fingers = []
    
    # Thumb
    fingers.append(
        hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x >
        hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP].x
    )
    
    tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP
    ]
    
    pips = [
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.PINKY_PIP
    ]
    
    for tip, pip in zip(tips, pips):
        fingers.append(
            hand_landmarks.landmark[tip].y <
            hand_landmarks.landmark[pip].y
        )
    
    return fingers

# -----------------------------
# Helper: Calculate Distance (Stability Check)
# -----------------------------
def calculate_distance(x1, y1, x2, y2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

# -----------------------------
# Main Loop
# -----------------------------
print("\n" + "="*70)
print("🎨 SMART BOARD - OPTIMIZED VERSION")
print("="*70)
print("HAND GESTURES:")
print("  ✍️  Index Finger Only        → DRAW")
print("  ✋  Index + Middle Fingers   → PAUSE (Stop Drawing)")
print("  ✊  Closed Fist (All Down)   → CLEAR CANVAS")
print("\nKEYBOARD CONTROLS:")
print("  Colors: R (Red) | G (Green) | B (Blue) | Y (Yellow)")
print("  Actions: S (Save) | C (Clear) | Q (Quit)")
print("  Brush: + (Bigger) | - (Smaller)")
print("="*70 + "\n")

# Gesture state tracking
current_gesture = None
gesture_stable_count = 0
GESTURE_STABILITY_THRESHOLD = 3  # Need 3 consecutive frames to confirm gesture

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    frame_count += 1
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    
    if canvas is None:
        canvas = np.zeros_like(frame)
    
    # Process hand detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False  # Performance boost
    result = hands.process(rgb)
    rgb.flags.writeable = True
    
    detected_gesture = None
    
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            
            # Draw hand skeleton
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
            
            fingers = fingers_up(hand_landmarks)
            
            # Get index finger tip position
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            x, y = int(index_tip.x * w), int(index_tip.y * h)
            
            # Apply smoothing
            smooth_x, smooth_y = smooth_coordinates(x, y)
            
            # Determine gesture
            # ✍️ DRAW MODE: Only index finger up
            if fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
                detected_gesture = "DRAW"
                
                # Draw cursor
                cv2.circle(frame, (smooth_x, smooth_y), 15, draw_color, 2)
                cv2.circle(frame, (smooth_x, smooth_y), 5, draw_color, -1)
                
                # Initialize drawing if starting
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = smooth_x, smooth_y
                
                # Calculate movement distance for stability
                move_distance = calculate_distance(prev_x, prev_y, smooth_x, smooth_y)
                
                # Only draw if movement is reasonable (not a jitter spike)
                if move_distance < 100:  # Max pixels per frame
                    # Draw line with anti-aliasing
                    cv2.line(canvas, (prev_x, prev_y), (smooth_x, smooth_y),
                            draw_color, brush_thickness, lineType=cv2.LINE_AA)
                
                prev_x, prev_y = smooth_x, smooth_y
            
            # ✋ STOP DRAWING: Index + Middle fingers up
            elif fingers[1] and fingers[2]:
                detected_gesture = "STOP"
                cv2.circle(frame, (smooth_x, smooth_y), 20, (0, 255, 255), 3)
                cv2.line(frame, (smooth_x - 15, smooth_y), (smooth_x + 15, smooth_y), 
                        (0, 255, 255), 3)
                cv2.line(frame, (smooth_x, smooth_y - 15), (smooth_x, smooth_y + 15), 
                        (0, 255, 255), 3)
                prev_x, prev_y = 0, 0
                x_buffer.clear()
                y_buffer.clear()
            
            # ✊ CLEAR CANVAS: All fingers down (fist)
            elif not any(fingers):
                detected_gesture = "CLEAR"
                cv2.putText(frame, "CLEARING...", (smooth_x - 80, smooth_y - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Other gesture combinations - do nothing
            else:
                detected_gesture = None
                prev_x, prev_y = 0, 0
    
    else:
        # No hand detected
        prev_x, prev_y = 0, 0
        x_buffer.clear()
        y_buffer.clear()
        detected_gesture = None
    
    # Gesture stability check for CLEAR action
    if detected_gesture == "CLEAR":
        if current_gesture == "CLEAR":
            gesture_stable_count += 1
            if gesture_stable_count >= GESTURE_STABILITY_THRESHOLD:
                canvas = np.zeros_like(frame)
                print("🗑️  Canvas cleared!")
                gesture_stable_count = 0
        else:
            current_gesture = "CLEAR"
            gesture_stable_count = 1
    else:
        current_gesture = detected_gesture
        gesture_stable_count = 0
    
    # Merge canvas and camera with optimized blending
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    
    # Apply masks
    frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    canvas_fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    frame = cv2.add(frame_bg, canvas_fg)
    
    # -----------------------------
    # Enhanced UI Panel
    # -----------------------------
    # Top bar background
    cv2.rectangle(frame, (0, 0), (w, 100), (40, 40, 40), -1)
    cv2.rectangle(frame, (0, 0), (w, 100), (0, 255, 0), 2)
    
    # Gesture status
    if detected_gesture == "DRAW":
        status_text = "✍️  DRAWING"
        status_color = (0, 255, 0)
    elif detected_gesture == "STOP":
        status_text = "✋ PAUSED"
        status_color = (0, 255, 255)
    elif detected_gesture == "CLEAR":
        status_text = "✊ CLEARING..."
        status_color = (0, 0, 255)
    else:
        status_text = "👋 NO GESTURE"
        status_color = (128, 128, 128)
    
    cv2.putText(frame, status_text, (10, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)
    
    # Instructions
    cv2.putText(frame, "Gestures: Index=Draw | Index+Middle=Stop | Fist=Clear",
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "Keys: R/G/B/Y=Colors | S=Save | C=Clear | +/-=Size | Q=Quit",
                (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Color & brush indicator (right side)
    indicator_x = w - 150
    cv2.rectangle(frame, (indicator_x, 10), (w - 10, 90), (60, 60, 60), -1)
    cv2.rectangle(frame, (indicator_x, 10), (w - 10, 90), draw_color, 3)
    
    # Color preview
    cv2.rectangle(frame, (indicator_x + 10, 20), (indicator_x + 60, 50), draw_color, -1)
    cv2.rectangle(frame, (indicator_x + 10, 20), (indicator_x + 60, 50), (255, 255, 255), 2)
    
    # Brush size text
    cv2.putText(frame, f"Size: {brush_thickness}", (indicator_x + 10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Brush preview
    preview_y = 70
    cv2.circle(frame, (indicator_x + 100, preview_y), brush_thickness, draw_color, -1)
    cv2.circle(frame, (indicator_x + 100, preview_y), brush_thickness, (255, 255, 255), 1)
    
    # FPS counter (optional)
    cv2.putText(frame, f"FPS: {int(cap.get(cv2.CAP_PROP_FPS))}", (w - 100, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    cv2.imshow("Smart Board Pro", frame)
    
    # Set window to fullscreen (do this only once at the beginning)
    if frame_count == 1:
        cv2.namedWindow("Smart Board Pro", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Smart Board Pro", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    # -----------------------------
    # Keyboard Controls
    # -----------------------------
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        print("\n👋 Exiting Smart Board...")
        break
    
    elif key == ord('c'):
        canvas = np.zeros_like(frame)
        print("🗑️  Canvas cleared (Keyboard)")
    
    elif key == ord('r'):
        draw_color = (0, 0, 255)
        print("🔴 Color: RED")
    
    elif key == ord('g'):
        draw_color = (0, 255, 0)
        print("🟢 Color: GREEN")
    
    elif key == ord('b'):
        draw_color = (255, 0, 0)
        print("🔵 Color: BLUE")
    
    elif key == ord('y'):
        draw_color = (0, 255, 255)
        print("🟡 Color: YELLOW")
    
    elif key == ord('p'):
        draw_color = (255, 0, 255)
        print("🟣 Color: PURPLE")
    
    elif key == ord('w'):
        draw_color = (255, 255, 255)
        print("⚪ Color: WHITE")
    
    elif key == ord('+') or key == ord('='):
        brush_thickness = min(brush_thickness + 2, 50)
        print(f"🖌️  Brush size: {brush_thickness}")
    
    elif key == ord('-') or key == ord('_'):
        brush_thickness = max(brush_thickness - 2, 2)
        print(f"🖌️  Brush size: {brush_thickness}")
    
    elif key == ord('s'):
        if not os.path.exists("drawings"):
            os.makedirs("drawings")
        filename = f"drawings/drawing_{save_count}.png"
        cv2.imwrite(filename, canvas)
        print(f"💾 Saved: {filename}")
        save_count += 1

# Cleanup
cap.release()
cv2.destroyAllWindows()
hands.close()
print("\n✅ Smart Board closed successfully!")