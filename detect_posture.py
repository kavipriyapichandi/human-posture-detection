import cv2
import torch
import numpy as np
import time


def load_model(weights_path: str):
    """
    Loads the trained YOLOv5 model.
    :param weights_path: Path to the trained YOLOv5 model weights (.pt file)
    :return: Loaded PyTorch model
    """
    print("[INFO] Loading YOLOv5 model...")
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=weights_path, force_reload=False)
    print("[INFO] Model loaded successfully ")
    return model


def process_frame(model, frame):
    """
    Runs posture detection on a single video frame.
    :param model: YOLOv5 model
    :param frame: Input frame from video or webcam
    :return: Annotated frame with bounding boxes and labels
    """
    results = model(frame)
    annotated_frame = np.squeeze(results.render())
    return annotated_frame


def run_detection(video_source=0, weights_path='results/model_weights/best.pt'):
    """
    Runs real-time human posture detection.
    :param video_source: Webcam (0) or video file path
    :param weights_path: Model weights file
    """
    # Load YOLOv5 model
    model = load_model(weights_path)

    # Open video stream
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("[ERROR] Unable to open video source.")
        return

    print("[INFO] Starting posture detection. Press 'q' to quit.\n")

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream reached.")
            break

        # Run detection
        annotated_frame = process_frame(model, frame)

        # Display the output
        cv2.imshow(" Human Posture Detection", annotated_frame)

        # Calculate FPS (Frames per second)
        frame_count += 1
        if frame_count % 10 == 0:
            fps = frame_count / (time.time() - start_time)
            print(f"[INFO] Processing at {fps:.2f} FPS")

        # Exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Detection stopped by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program terminated successfully.")


if __name__ == "__main__":
    # Example: run_detection('test_videos/posture.mp4')
    run_detection(video_source=0)