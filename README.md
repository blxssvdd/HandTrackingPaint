# Hand Tracking Paint

A small computer vision project for drawing on a virtual canvas using hand gestures. The app uses MediaPipe hand landmark detection and OpenCV to track your hand in real time, then lets you draw or erase with simple finger gestures.

## What it does

- Captures video from your webcam.
- Detects hand landmarks with `MediaPipe`.
- Tracks fingertip movement to draw on a canvas.
- Uses a two-finger gesture to switch between drawing and erasing.
- Displays a live preview with the hand skeleton, current mode, FPS, and color selection.

## Files

- `drawing1.py` - a single-hand drawing demo using the MediaPipe hand landmarker.
- `drawinghand.py` - a more advanced version with support for two hands, smoother tracking, and mirrored handedness handling.
- `hand_landmarker.task` - the MediaPipe model asset used by both scripts.

## Requirements

- Python 3.8 or newer
- OpenCV (`opencv-python`)
- MediaPipe Tasks for Python (`mediapipe`) 
- NumPy

## Installation

1. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install opencv-python mediapipe numpy
   ```

## Usage

Run one of the scripts with Python:

```bash
python drawing1.py
```

or

```bash
python drawinghand.py
```

Make sure `hand_landmarker.task` is present in the same folder as the script.

## Controls

- `q` - quit the application
- `c` - clear the canvas
- `1` - red
- `2` - green
- `3` - blue
- `4` - yellow
- `5` - purple

## Notes

- The program flips the webcam feed horizontally for a mirror-like experience.
- Gesture detection is based on fingertip positions and simple raised-finger logic.
- `drawinghand.py` includes support for both left and right hands and better handling of selfie-mode labels.

Enjoy experimenting with hand tracking and drawing directly from your webcam!