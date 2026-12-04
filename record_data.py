import cv2
import mediapipe as mp
import time
import numpy as np
import os
import shutil

# author Vedant Patel
# Script specifically for recording data for the CNN

# Setup the MediaPipe Tasks API objects
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Global variable to store the latest result from the async callback
latest_hand_result = None

# The 21 connections that make up the "stick model" of a hand
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index Finger
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle Finger
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring Finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                               # Wrist to Pinky
]

# Per-finger colors for both live display and saved images (BGR format)
FINGER_COLORS = [
    {"connections": [(0,1),(1,2),(2,3),(3,4)],            "color": (0,  140, 255)},  # Thumb  — Orange
    {"connections": [(0,5),(5,6),(6,7),(7,8)],            "color": (0,  255,  80)},  # Index  — Lime green
    {"connections": [(5,9),(9,10),(10,11),(11,12)],       "color": (255, 50, 200)},  # Middle — Purple
    {"connections": [(9,13),(13,14),(14,15),(15,16)],     "color": (50,  50, 255)},  # Ring   — Red
    {"connections": [(13,17),(17,18),(18,19),(19,20)],    "color": (255, 200,  0)},  # Pinky  — Cyan
    {"connections": [(0,17)],                            "color": (200, 200, 200)},  # Palm   — Gray
]

# Joint dot colors by landmark position (all distinct from finger colors and black bg)
LANDMARK_COLORS = {
    **{i: (0,   255, 255) for i in [4, 8, 12, 16, 20]},          # Fingertips  — Yellow
    **{i: (255,   0,   0) for i in [2, 3, 6, 7, 10, 11, 14, 15, 18, 19]},  # Middle knuckles — Blue
    **{i: (255, 255, 255) for i in [0, 1, 5, 9, 13, 17]},        # Base + wrist — White
}

# Callback function to receive the results from MediaPipe
def process_result(result, output_image, timestamp_ms):
    global latest_hand_result
    latest_hand_result = result

# Configure the Hand Landmarker for single hand, live stream mode
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=1,  # Set to 1 for a single hand
    min_hand_detection_confidence=0.7, # High accuracy
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    result_callback=process_result
)

# Ask the user which letter they are recording
print("="*50)
target_letter = input("Enter the letter you are recording (e.g., A, B, C): ").strip().upper()
if not target_letter:
    target_letter = "UNKNOWN"

# Setup the learning_dataset directory
capture_dir = os.path.join("learning_dataset", target_letter)
if not os.path.exists(capture_dir):
    os.makedirs(capture_dir)
    
print(f"All captures will be saved to: {capture_dir}")
print("="*50)

# Open the webcam
cap = cv2.VideoCapture(0)

# We need a monotonically increasing timestamp for live stream mode
timestamp_ms = 0

# Variable to track when to capture the hand gesture
capture_time = 0

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip frame horizontally for selfie view
        frame = cv2.flip(frame, 1)
        
        # MediaPipe requires RGB images wrapped in an mp.Image object
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process the image asynchronously (results go to the callback function)
        timestamp_ms += 1
        landmarker.detect_async(mp_image, timestamp_ms)
        
        # Draw the results on the frame
        height, width, _ = frame.shape
        
        # Draw buttons on the frame (Clear, Action, Space)
        # CLEAR (Top Left) - RED
        clear_btn_x1, clear_btn_y1, clear_btn_x2, clear_btn_y2 = 10, 10, 180, 110
        cv2.rectangle(frame, (clear_btn_x1, clear_btn_y1), (clear_btn_x2, clear_btn_y2), (0, 0, 255), -1)
        cv2.putText(frame, "CLEAR", (clear_btn_x1 + 25, clear_btn_y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # ACTION (Top Center) - GREEN
        action_btn_w, action_btn_h = 170, 100
        action_btn_x1 = int(width / 2) - int(action_btn_w / 2)
        action_btn_y1 = 130
        action_btn_x2 = action_btn_x1 + action_btn_w
        action_btn_y2 = action_btn_y1 + action_btn_h
        cv2.rectangle(frame, (action_btn_x1, action_btn_y1), (action_btn_x2, action_btn_y2), (0, 200, 0), -1)
        cv2.putText(frame, "ACTION", (action_btn_x1 + 20, action_btn_y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

        # SPACE (Top Right) - BLUE
        space_btn_w = 170
        space_btn_x1 = width - space_btn_w - 10
        space_btn_y1 = 10
        space_btn_x2 = space_btn_x1 + space_btn_w
        space_btn_y2 = space_btn_y1 + action_btn_h
        cv2.rectangle(frame, (space_btn_x1, space_btn_y1), (space_btn_x2, space_btn_y2), (255, 0, 0), -1)
        cv2.putText(frame, "SPACE", (space_btn_x1 + 25, space_btn_y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        if latest_hand_result and latest_hand_result.hand_landmarks:
            for hand_landmarks in latest_hand_result.hand_landmarks:
                # Extract coordinates (MediaPipe gives relative coords 0.0 - 1.0)
                x_coords = [lm.x * width for lm in hand_landmarks]
                y_coords = [lm.y * height for lm in hand_landmarks]
                
                # Bounding box coordinates
                x_min, x_max = int(min(x_coords)), int(max(x_coords))
                y_min, y_max = int(min(y_coords)), int(max(y_coords))
                
                # Draw the bounding box
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                
                # Draw connections with per-finger colors
                for finger in FINGER_COLORS:
                    clr = finger["color"]
                    for connection in finger["connections"]:
                        start_point = (int(x_coords[connection[0]]), int(y_coords[connection[0]]))
                        end_point   = (int(x_coords[connection[1]]), int(y_coords[connection[1]]))
                        cv2.line(frame, start_point, end_point, clr, 3)

                # Draw joint dots — color by position (tip/middle/base)
                for idx, (x, y) in enumerate(zip(x_coords, y_coords)):
                    dot_clr = LANDMARK_COLORS.get(idx, (255, 255, 255))
                    cv2.circle(frame, (int(x), int(y)), 5, dot_clr, -1)

                # Check for button presses using the Index Finger Tip (Landmark 8)
                index_x, index_y = int(x_coords[8]), int(y_coords[8])
                
                # Check if inside CLEAR button
                if clear_btn_x1 < index_x < clear_btn_x2 and clear_btn_y1 < index_y < clear_btn_y2:
                    cv2.rectangle(frame, (clear_btn_x1, clear_btn_y1), (clear_btn_x2, clear_btn_y2), (100, 100, 255), -1) # Light Red
                    cv2.putText(frame, "CLEAR", (clear_btn_x1 + 25, clear_btn_y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    
                # Check if inside SPACE button
                if space_btn_x1 < index_x < space_btn_x2 and space_btn_y1 < index_y < space_btn_y2:
                    cv2.rectangle(frame, (space_btn_x1, space_btn_y1), (space_btn_x2, space_btn_y2), (255, 100, 100), -1) # Light Blue
                    cv2.putText(frame, "SPACE", (space_btn_x1 + 25, space_btn_y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                # Check if inside ACTION button
                if action_btn_x1 < index_x < action_btn_x2 and action_btn_y1 < index_y < action_btn_y2:
                    cv2.rectangle(frame, (action_btn_x1, action_btn_y1), (action_btn_x2, action_btn_y2), (100, 255, 100), -1) # Light Green
                    cv2.putText(frame, "ACTION", (action_btn_x1 + 20, action_btn_y1 + 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                    if capture_time == 0:
                        print(f"Capturing letter {target_letter} in 1 second...")
                        capture_time = time.time() + 1.0

        # Draw the bottom black bar and caption
        cv2.rectangle(frame, (0, height - 70), (width, height), (0, 0, 0), -1)
        cv2.putText(frame, f"Recording Data for: '{target_letter}'", (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Capture logic for CNN model
        if capture_time > 0:
            time_left = capture_time - time.time()
            if time_left > 0:
                cv2.putText(frame, f"Capturing in {time_left:.1f}s...", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                if latest_hand_result and latest_hand_result.hand_landmarks:
                    hand_lms = latest_hand_result.hand_landmarks[0]
                    xs = [lm.x * width for lm in hand_lms]
                    ys = [lm.y * height for lm in hand_lms]
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    
                    w, h = max_x - min_x, max_y - min_y
                    if w > 0 and h > 0:
                        IMG_SIZE = 224
                        scale = (IMG_SIZE - 40) / max(w, h)
                        white_bg = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                        
                        scaled_xs = [(x - min_x) * scale + (IMG_SIZE - w * scale) / 2 for x in xs]
                        scaled_ys = [(y - min_y) * scale + (IMG_SIZE - h * scale) / 2 for y in ys]
                        
                        # Draw connections with per-finger colors in saved image
                        for finger in FINGER_COLORS:
                            clr = finger["color"]
                            for connection in finger["connections"]:
                                pt1 = (int(scaled_xs[connection[0]]), int(scaled_ys[connection[0]]))
                                pt2 = (int(scaled_xs[connection[1]]), int(scaled_ys[connection[1]]))
                                cv2.line(white_bg, pt1, pt2, clr, 4)

                        # Draw joint dots — color by position (tip/middle/base)
                        for idx, (x, y) in enumerate(zip(scaled_xs, scaled_ys)):
                            dot_clr = LANDMARK_COLORS.get(idx, (255, 255, 255))
                            cv2.circle(white_bg, (int(x), int(y)), 6, dot_clr, -1)

                        filename = os.path.join(capture_dir, f"{target_letter}_{int(time.time()*1000)}.png")
                        cv2.imwrite(filename, white_bg)
                        print(f"Saved {filename}")
                capture_time = 0

        # Show the video feed
        cv2.imshow("Data Recorder", frame)
        
        # Press 'q' or 'Q' to quit
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break

cap.release()
cv2.destroyAllWindows()