import cv2
import os
from datetime import datetime


def draw_label(frame, label, x, y, color=(0, 255, 0)):
    """
    Draws a text label on the image frame.
    """
    cv2.putText(frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def save_output(frame, folder="results/output_images"):
    """
    Saves detected image output with timestamp.
    """
    if not os.path.exists(folder):
        os.makedirs(folder)

    filename = f"{folder}/output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(filename, frame)
    print(f"[INFO] Output saved as: {filename}")


def print_banner():
    """
    Prints stylish banner for CLI display.
    """
    print("=" * 60)
    print(" HUMAN POSTURE DETECTION SYSTEM ")
    print("=" * 60)