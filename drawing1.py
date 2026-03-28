import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat
import numpy as np
import time
from collections import deque

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

COLORS = {
    'red': (0, 0, 255),
    'green': (0, 255, 0),
    'blue': (255, 0, 0),
    'yellow': (0, 255, 255),
    'purple': (255, 0, 255),
}

COLOR_NAMES = ['red', 'green', 'blue', 'yellow', 'purple']
current_color_idx = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

canvas = np.ones((frame_height, frame_width, 3), dtype=np.uint8) * 255
drawing_color = COLORS['red']
eraser_radius = 40
brush_radius = 8
prev_pos = None
action = "None"

frame_count = 0
fps_time = time.time()
current_fps = 0

smoothing_buffer_size = 3
tip_buffer = deque(maxlen=smoothing_buffer_size)
hand_detected = False
detection_timeout = 0


def smooth_position(buffer):
    if len(buffer) == 0:
        return None
    avg_x = np.mean([p[0] for p in buffer])
    avg_y = np.mean([p[1] for p in buffer])
    return (int(avg_x), int(avg_y))


def get_landmarks(hand_landmarks_data):
    return hand_landmarks_data.landmarks if hasattr(hand_landmarks_data, 'landmarks') else hand_landmarks_data


def is_fingertip_raised(landmarks, tip_idx, pip_idx):
    return landmarks[tip_idx].y < landmarks[pip_idx].y


def check_gesture(landmarks):
    thumb_tip = (int(landmarks[4].x * frame_width), int(landmarks[4].y * frame_height))
    index_tip = (int(landmarks[8].x * frame_width), int(landmarks[8].y * frame_height))
    middle_tip = (int(landmarks[12].x * frame_width), int(landmarks[12].y * frame_height))
    ring_tip = (int(landmarks[16].x * frame_width), int(landmarks[16].y * frame_height))
    pinky_tip = (int(landmarks[20].x * frame_width), int(landmarks[20].y * frame_height))
    
    index_raised = is_fingertip_raised(landmarks, 8, 6)
    middle_raised = is_fingertip_raised(landmarks, 12, 10)
    ring_raised = is_fingertip_raised(landmarks, 16, 14)
    pinky_raised = is_fingertip_raised(landmarks, 20, 18)
    
    if index_raised and not middle_raised and not ring_raised and not pinky_raised:
        return 'Drawing', index_tip
    
    if index_raised and middle_raised and not ring_raised and not pinky_raised:
        return 'Erasing', index_tip
    
    return 'None', index_tip


def draw_hand_skeleton(image, landmarks):
    h, w = image.shape[:2]
    
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        start_landmark = landmarks[start_idx]
        end_landmark = landmarks[end_idx]
        
        start_pos = (int(start_landmark.x * w), int(start_landmark.y * h))
        end_pos = (int(end_landmark.x * w), int(end_landmark.y * h))
        
        cv2.line(image, start_pos, end_pos, (0, 255, 0), 2)
    
    for idx, landmark in enumerate(landmarks):
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(image, (x, y), 4, (0, 255, 0), -1)
        cv2.circle(image, (x, y), 4, (255, 255, 255), 1)


while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
    
    detection_result = detector.detect(mp_image)
    
    if detection_result.hand_landmarks:
        hand_landmarks = detection_result.hand_landmarks[0]
        landmarks = get_landmarks(hand_landmarks)
        
        new_action, raw_tip_pos = check_gesture(landmarks)
        
        tip_buffer.append(raw_tip_pos)
        smoothed_tip_pos = smooth_position(tip_buffer)
        
        hand_detected = True
        detection_timeout = 5
        
        if new_action == 'Drawing':
            action = 'Drawing'
            if prev_pos is not None and smoothed_tip_pos is not None:
                cv2.line(canvas, prev_pos, smoothed_tip_pos, drawing_color, brush_radius)
            if smoothed_tip_pos is not None:
                prev_pos = smoothed_tip_pos
        
        elif new_action == 'Erasing':
            action = 'Erasing'
            if smoothed_tip_pos is not None:
                cv2.circle(canvas, smoothed_tip_pos, eraser_radius, (255, 255, 255), -1)
                prev_pos = smoothed_tip_pos
        
        else:
            action = 'None'
            prev_pos = None
    
    else:
        detection_timeout -= 1
        if detection_timeout <= 0:
            hand_detected = False
            action = 'None'
            prev_pos = None
            tip_buffer.clear()
    
    frame_count += 1
    current_time = time.time()
    
    if current_time - fps_time >= 1.0:
        current_fps = frame_count
        frame_count = 0
        fps_time = current_time
    
    output = cv2.addWeighted(frame, 0.6, canvas, 0.4, 0)
    
    if detection_result.hand_landmarks:
        landmarks = get_landmarks(detection_result.hand_landmarks[0])
        draw_hand_skeleton(output, landmarks)
    
    cv2.putText(output, f"FPS: {current_fps}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    
    if action == 'Drawing':
        cv2.putText(output, "Drawing", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    elif action == 'Erasing':
        cv2.putText(output, "Erasing", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 2)
    else:
        cv2.putText(output, "None", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
    
    current_color_name = COLOR_NAMES[current_color_idx]
    cv2.putText(output, f"Color: {current_color_name.upper()}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, drawing_color, 2)
    
    color_info = "1=Red 2=Green 3=Blue 4=Yellow 5=Purple"
    cv2.putText(output, color_info, (10, frame_height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.putText(output, "Press 'q' to quit | 'c' to clear", (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow('Hand Tracking - Paint', output)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.ones((frame_height, frame_width, 3), dtype=np.uint8) * 255
    elif key == ord('1'):
        current_color_idx = 0
        drawing_color = COLORS['red']
    elif key == ord('2'):
        current_color_idx = 1
        drawing_color = COLORS['green']
    elif key == ord('3'):
        current_color_idx = 2
        drawing_color = COLORS['blue']
    elif key == ord('4'):
        current_color_idx = 3
        drawing_color = COLORS['yellow']
    elif key == ord('5'):
        current_color_idx = 4
        drawing_color = COLORS['purple']

cap.release()
cv2.destroyAllWindows()


while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
    
    detection_result = detector.detect(mp_image)
    
    if detection_result.hand_landmarks:
        hand_landmarks = detection_result.hand_landmarks[0]
        landmarks = get_landmarks(hand_landmarks)
        
        new_action, tip_pos = check_gesture(landmarks)
        
        if new_action == 'Drawing':
            action = 'Drawing'
            if prev_pos is not None:
                cv2.line(canvas, prev_pos, tip_pos, drawing_color, brush_radius)
            prev_pos = tip_pos
        
        elif new_action == 'Erasing':
            action = 'Erasing'
            cv2.circle(canvas, tip_pos, eraser_radius, (255, 255, 255), -1)
            prev_pos = tip_pos
        
        else:
            action = 'None'
            prev_pos = None
    
    else:
        action = 'None'
        prev_pos = None
    
    frame_count += 1
    current_time = time.time()
    
    if current_time - fps_time >= 1.0:
        current_fps = frame_count
        frame_count = 0
        fps_time = current_time
    
    output = cv2.addWeighted(frame, 0.6, canvas, 0.4, 0)
    
    if detection_result.hand_landmarks:
        landmarks = get_landmarks(detection_result.hand_landmarks[0])
        draw_hand_skeleton(output, landmarks)
    
    cv2.putText(output, f"FPS: {current_fps}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    
    if action == 'Drawing':
        cv2.putText(output, "Drawing", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    elif action == 'Erasing':
        cv2.putText(output, "Erasing", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 2)
    else:
        cv2.putText(output, "None", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
    
    current_color_name = COLOR_NAMES[current_color_idx]
    cv2.putText(output, f"Color: {current_color_name.upper()}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, drawing_color, 2)
    
    color_info = "1=Red 2=Green 3=Blue 4=Yellow 5=Purple"
    cv2.putText(output, color_info, (10, frame_height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.putText(output, "Press 'q' to quit | 'c' to clear", (10, frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow('Hand Tracking - Paint', output)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.ones((frame_height, frame_width, 3), dtype=np.uint8) * 255
    elif key == ord('1'):
        current_color_idx = 0
        drawing_color = COLORS['red']
    elif key == ord('2'):
        current_color_idx = 1
        drawing_color = COLORS['green']
    elif key == ord('3'):
        current_color_idx = 2
        drawing_color = COLORS['blue']
    elif key == ord('4'):
        current_color_idx = 3
        drawing_color = COLORS['yellow']
    elif key == ord('5'):
        current_color_idx = 4
        drawing_color = COLORS['purple']

cap.release()
cv2.destroyAllWindows()
