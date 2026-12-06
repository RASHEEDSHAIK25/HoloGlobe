
import cv2
import mediapipe as mp
import numpy as np

print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)

camera = cv2.VideoCapture(0)

if camera.isOpened():
    print("Webcam: Connected successfully")
else:
    print("Webcam: Connection failed")

camera.release()

print("Setup test completed")
