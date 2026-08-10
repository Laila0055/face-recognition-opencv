# Face Recognition using OpenCV

A simple Python project that performs real-time face detection through a webcam using OpenCV and a pre-trained Haar Cascade classifier.

## Overview

The program opens the webcam, reads the video feed frame by frame, and uses a pre-trained Haar Cascade model to detect faces in each frame. It draws a green rectangle around every detected face along with a live face count. The program runs until the user presses `q` to exit.

## Tech Stack

- Python 3.x
- OpenCV (`opencv-python`)
- Visual Studio Code

## Setup & Run

**1. Install the dependency**
```bash
pip3 install -r requirements.txt
```

**2. Run the script**
```bash
python3 face_detection.py
```

A window will open showing the live camera feed with detected faces outlined. Press **`q`** to close the program.

## How It Works

The script loads OpenCV's built-in Haar Cascade classifier (`cv2.CascadeClassifier`), which was pre-trained on millions of face images. It captures video from the webcam using `cv2.VideoCapture(0)`, converts each frame to grayscale for faster processing, then runs `detectMultiScale()` to locate faces and get their coordinates. Each detected face is highlighted with `cv2.rectangle()`, and the result is displayed live with `cv2.imshow()`.

## Future Improvements

Add identity recognition (not just detection) using the `face_recognition` library or OpenCV's LBPH recognizer.
