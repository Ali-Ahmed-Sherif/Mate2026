import cv2
import numpy as np
from ultralytics import YOLO
import time

def load_calibration(calibration_file):
    """Load camera calibration parameters from file."""
    try:
        calibration_data = np.load(calibration_file)
        camera_matrix = calibration_data['camera_matrix']
        dist_coeffs = calibration_data['dist_coeffs']
        print("Calibration loaded successfully")
        print(f"Camera Matrix:\n{camera_matrix}")
        print(f"Distortion Coefficients:\n{dist_coeffs}")
        return camera_matrix, dist_coeffs
    except Exception as e:
        print(f"Error loading calibration file: {e}")
        return None, None

def undistort_frame(frame, camera_matrix, dist_coeffs):
    """Undistort frame using calibration parameters."""
    if camera_matrix is None or dist_coeffs is None:
        return frame
    
    h, w = frame.shape[:2]
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), 1, (w, h)
    )
    
    # Undistort
    undistorted = cv2.undistort(
        frame, camera_matrix, dist_coeffs, None, new_camera_matrix
    )
    
    # Crop to ROI (optional)
    x, y, w, h = roi
    if w > 0 and h > 0:
        undistorted = undistorted[y:y+h, x:x+w]
    
    return undistorted

def stable_color_from_name(name):
    """Generate a consistent color for a given class name."""
    hash_val = hash(name)
    np.random.seed(hash_val & 0xFFFFFFFF)
    color = tuple(np.random.randint(0, 255, 3).tolist())
    np.random.seed()
    return color

def draw_label(frame, x, y, text, color):
    """Draw label with colored background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    
    # Draw background rectangle
    cv2.rectangle(
        frame,
        (x, y - text_height - baseline - 5),
        (x + text_width, y),
        color,
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (x, y - baseline - 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness
    )

def draw_detections_and_count(
    frame,
    result,
    class_names,
    conf_thres=0.25,
    target_class_id=0
):
    """
    Draws bounding boxes only for European Green Crab (class 0).
    Returns count of detections.
    """
    target_count = 0

    if result.boxes is None or len(result.boxes) == 0:
        return frame, target_count

    boxes = result.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        # Only process European Green Crab (class 0)
        if k != target_class_id:
            continue
            
        if c < conf_thres:
            continue

        target_count += 1

        label = class_names[k] if (class_names and k < len(class_names)) else str(k)
        color = stable_color_from_name(label)

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label
        text = f"{label} {c:.2f}"
        draw_label(frame, x1, y1, text, color)

    return frame, target_count

def draw_count_overlay(frame, count):
    """Draw a professional-looking count overlay in top-left corner."""
    # Configuration
    padding = 20
    box_height = 80
    box_width = 280
    
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (padding, padding),
        (padding + box_width, padding + box_height),
        (0, 0, 0),
        -1
    )
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Border
    cv2.rectangle(
        frame,
        (padding, padding),
        (padding + box_width, padding + box_height),
        (0, 255, 0),
        2
    )
    
    # Text: Label
    cv2.putText(
        frame,
        "European Green Crabs",
        (padding + 10, padding + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    
    # Text: Count (larger)
    cv2.putText(
        frame,
        f"Count: {count}",
        (padding + 10, padding + 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

def main():
    # Load camera calibration
    calibration_file = "camera_calibration.npz"  # Change this to your calibration file path
    camera_matrix, dist_coeffs = load_calibration(calibration_file)
    
    # GStreamer pipeline for IP camera
    gst_pipeline = (
        "rtspsrc latency=0 location=rtsp://admin:VortexROV2025@192.168.33.64:554/Streaming/Channels/101 ! "
        "queue max-size-buffers=0 max-size-bytes=0 max-size-time=0 ! decodebin ! videoconvert ! videoscale ! "
        "video/x-raw,width=1280,height=720 ! appsink max-buffers=1 drop=false"
    )
    
    # Load YOLO model
    print("Loading YOLO model...")
    model = YOLO("yolo26_s_best.onnx", task="detect")
    
    # Define class names
    class_names = ["European Green crab"]
    
    # Open video stream
    print("Connecting to IP camera...")
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    
    if not cap.isOpened():
        print("Error: Could not open video stream")
        return
    
    print("Stream opened successfully. Starting detection...")
    
    # Performance tracking
    fps_time = time.time()
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Failed to grab frame")
                break
            
            # Undistort frame using calibration
            if camera_matrix is not None and dist_coeffs is not None:
                frame = undistort_frame(frame, camera_matrix, dist_coeffs)
            
            # Run YOLO detection
            results = model(frame, verbose=False)
            
            # Draw detections (only European Green Crab - class 0)
            annotated_frame, crab_count = draw_detections_and_count(
                frame,
                results[0],
                class_names,
                conf_thres=0.25,
                target_class_id=0
            )
            
            # Draw count overlay in top-left corner
            draw_count_overlay(annotated_frame, crab_count)
            
            # Calculate FPS
            frame_count += 1
            if frame_count >= 30:
                fps = frame_count / (time.time() - fps_time)
                fps_time = time.time()
                frame_count = 0
                print(f"FPS: {fps:.2f} | European Green Crabs detected: {crab_count}")
            
            # Display frame
            cv2.imshow("Crab Detection", annotated_frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStopping detection...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Stream closed")

if __name__ == "__main__":
    main()