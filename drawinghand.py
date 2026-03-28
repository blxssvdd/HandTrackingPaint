import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat
import numpy as np
import time
from collections import deque

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65,
)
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
    'white': (255, 255, 255),
    'black': (0, 0, 0),
}

COLOR_NAMES = ['red', 'green', 'blue', 'yellow', 'purple', 'white', 'black']
current_color_idx = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

canvas = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
canvas_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
drawing_color = COLORS['red']
eraser_radius = 40
brush_radius = 8
prev_pos = {'Left': None, 'Right': None}
action = "None"
active_hand = "None"
hand_status = {
    'Left': 'None',
    'Right': 'None',
}

frame_count = 0
fps_time = time.time()
current_fps = 0

smoothing_buffer_size = 3
tip_buffer = {
    'Left': deque(maxlen=smoothing_buffer_size),
    'Right': deque(maxlen=smoothing_buffer_size),
}
hand_detected = False
detection_timeout = 0

video_timestamp_ms = 0


def smooth_position(buffer):
    if len(buffer) == 0:
        return None
    avg_x = np.mean([p[0] for p in buffer])
    avg_y = np.mean([p[1] for p in buffer])
    return (int(avg_x), int(avg_y))


def get_landmarks(hand_landmarks_data):
    return hand_landmarks_data.landmarks if hasattr(hand_landmarks_data, 'landmarks') else hand_landmarks_data


def landmarks_to_array(landmarks):
    return np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)


def _selfie_label_from_handedness(detection_result, mp_index: int):
    if (
        not detection_result.handedness
        or mp_index >= len(detection_result.handedness)
        or not detection_result.handedness[mp_index]
    ):
        return None
    raw = detection_result.handedness[mp_index][0].category_name
    if not raw:
        return None
    c = raw.capitalize()
    if c == 'Left':
        return 'Right'
    if c == 'Right':
        return 'Left'
    return None


def mirror_labels_for_selfie(detection_result):
    if not detection_result.hand_landmarks:
        return []
    pairs = []
    for i, hl in enumerate(detection_result.hand_landmarks):
        lm = get_landmarks(hl)
        pairs.append((i, lm))
    pairs.sort(key=lambda p: p[1][0].x)
    n = len(pairs)
    if n == 1:
        mp_i, lm = pairs[0]
        label = _selfie_label_from_handedness(detection_result, mp_i)
        if label is None:
            wx = lm[0].x
            label = 'Left' if wx >= 0.5 else 'Right'
        return [(label, lm)]
    return [('Right', pairs[0][1]), ('Left', pairs[1][1])]


def draw_text(image, text, org, color=(255, 255, 255), scale=0.8, thickness=2):
    cv2.putText(
        image,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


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


def draw_hand_skeleton(image, landmarks, gesture='None'):
    h, w = image.shape[:2]
    if gesture == 'Drawing':
        skeleton_color = (255, 0, 0)
    elif gesture == 'Erasing':
        skeleton_color = (0, 255, 0)
    else:
        skeleton_color = (0, 255, 255)

    if isinstance(landmarks, np.ndarray):
        coords = landmarks
    else:
        coords = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)

    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        start_pos = (int(coords[start_idx, 0] * w), int(coords[start_idx, 1] * h))
        end_pos = (int(coords[end_idx, 0] * w), int(coords[end_idx, 1] * h))
        cv2.line(image, start_pos, end_pos, skeleton_color, 2)

    for x_norm, y_norm in coords:
        x = int(x_norm * w)
        y = int(y_norm * h)
        cv2.circle(image, (x, y), 4, skeleton_color, -1)
        cv2.circle(image, (x, y), 4, (255, 255, 255), 1)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)

    detection_result = detector.detect_for_video(mp_image, video_timestamp_ms)
    video_timestamp_ms += 33

    action = 'None'
    active_hand = 'None'

    labeled_hands = mirror_labels_for_selfie(detection_result)

    if labeled_hands:
        hand_detected = True
        detection_timeout = 5
        accepted_labels = {lab for lab, _ in labeled_hands}

        for label, landmarks in labeled_hands:
            gesture, tip_pos = check_gesture(landmarks)
            hand_status[label] = gesture

            if gesture != 'None':
                action = gesture
                active_hand = label
                tip_buffer[label].append(tip_pos)
                smoothed_tip_pos = smooth_position(tip_buffer[label])

                if gesture == 'Drawing':
                    if prev_pos[label] is not None and smoothed_tip_pos is not None:
                        cv2.line(canvas, prev_pos[label], smoothed_tip_pos, drawing_color, brush_radius)
                        cv2.line(canvas_mask, prev_pos[label], smoothed_tip_pos, 255, brush_radius)
                    if smoothed_tip_pos is not None:
                        prev_pos[label] = smoothed_tip_pos
                elif gesture == 'Erasing':
                    if smoothed_tip_pos is not None:
                        cv2.circle(canvas, smoothed_tip_pos, eraser_radius, (0, 0, 0), -1)
                        cv2.circle(canvas_mask, smoothed_tip_pos, eraser_radius, 0, -1)
                        prev_pos[label] = smoothed_tip_pos
            else:
                tip_buffer[label].clear()
                prev_pos[label] = None

        for lbl in ('Left', 'Right'):
            if lbl not in accepted_labels:
                hand_status[lbl] = 'None'
                tip_buffer[lbl].clear()
                prev_pos[lbl] = None
    else:
        detection_timeout -= 1
        if detection_timeout <= 0:
            hand_detected = False
            action = 'None'
            active_hand = 'None'
            prev_pos['Left'] = None
            prev_pos['Right'] = None
            tip_buffer['Left'].clear()
            tip_buffer['Right'].clear()
            hand_status['Left'] = 'None'
            hand_status['Right'] = 'None'

    frame_count += 1
    current_time = time.time()
    if current_time - fps_time >= 1.0:
        current_fps = frame_count
        frame_count = 0
        fps_time = current_time

    output = frame.copy()
    output[canvas_mask == 255] = canvas[canvas_mask == 255]

    for label, landmarks in labeled_hands:
        gesture = hand_status.get(label, 'None')
        draw_hand_skeleton(output, landmarks_to_array(landmarks), gesture)

    draw_text(output, f"FPS: {current_fps}", (10, 40), (255, 255, 255), 1.0, 2)

    if action == 'Drawing':
        draw_text(output, f"{active_hand} Drawing", (10, 100), (255, 0, 0), 1.2, 2)
    elif action == 'Erasing':
        draw_text(output, f"{active_hand} Erasing", (10, 100), (0, 255, 0), 1.2, 2)
    else:
        draw_text(output, "None", (10, 100), (200, 200, 200), 1.2, 2)

    current_color_name = COLOR_NAMES[current_color_idx]
    draw_text(output, f"Color: {current_color_name.upper()}", (10, 150), (255, 255, 255), 1.0, 2)

    color_info = "1=Red 2=Green 3=Blue 4=Yellow 5=Purple 6=White 7=Black"
    draw_text(output, color_info, (10, frame_height - 50), (255, 255, 255), 0.6, 1)
    draw_text(output, "Press 'q' to quit | 'c' to clear", (10, frame_height - 20), (255, 255, 255), 0.6, 1)
    cv2.imshow('Hand Tracking - Paint', output)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0
        canvas_mask[:] = 0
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
    elif key == ord('6'):
        current_color_idx = 5
        drawing_color = COLORS['white']
    elif key == ord('7'):
        current_color_idx = 6
        drawing_color = COLORS['black']

cap.release()
cv2.destroyAllWindows()
