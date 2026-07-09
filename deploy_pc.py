import onnxruntime as ort
import numpy as np
import cv2
# cv2 = OpenCV library for image/video processing
import time

# ── Settings ──────────────────────────────────────────────
MODEL_PATH = r"C:\Users\Bhavya Jain\OneDrive\Desktop\yolo26_win\best.onnx"
THRESHOLD  = 0.5       # confidence threshold
IMG_SIZE   = 640       # must match training size

# Your class names
CLASS_NAMES = ['C-ARM', 'Chairs', 'Medical_Display', 'Monitor', 'O-ARM']

# Colors for each class (BGR format for OpenCV)
COLORS = [
    (255, 0,   0),    # Blue   → C-ARM
    (0,   255, 0),    # Green  → Chairs
    (0,   0,   255),  # Red    → Medical_Display
    (255, 255, 0),    # Cyan   → Monitor
    (255, 0,   255),  # Purple → O-ARM
]

# ── Load Model ────────────────────────────────────────────
print("Loading ONNX model...")
session = ort.InferenceSession(
    MODEL_PATH,
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    # Tries GPU first, falls back to CPU
)
print(f"✅ Model loaded!")
print(f"Running on: {session.get_providers()[0]}")

input_name = session.get_inputs()[0].name
# input_name = 'images' (from our earlier analysis)

# ── Helper Functions ──────────────────────────────────────
def preprocess(frame):
    """
    Prepare image for model input
    frame = raw image from OpenCV (BGR, any size)
    returns = normalized float32 tensor (1,3,640,640)
    """
    # Resize to 640x640
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    # Convert BGR to RGB
    # OpenCV loads as BGR but model expects RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Transpose (H,W,C) → (C,H,W)
    img = img.transpose(2, 0, 1)

    # Normalize 0-255 → 0.0-1.0
    img = img.astype(np.float32) / 255.0

    # Add batch dimension (C,H,W) → (1,C,H,W)
    img = np.expand_dims(img, axis=0)

    return img


def postprocess(outputs, orig_shape, threshold=THRESHOLD):
    predictions = outputs[0][0]   # shape [300, 6]
    orig_h, orig_w = orig_shape[:2]

    # Scale factors from model input (640x640) back to original frame.
    # This matches the plain cv2.resize stretch used in preprocess.
    scale_x = orig_w / IMG_SIZE
    scale_y = orig_h / IMG_SIZE

    detections = []
    for pred in predictions:
        x1, y1, x2, y2 = pred[:4]      # already xyxy, in 640-pixel space
        confidence = pred[4]
        class_id   = int(pred[5])

        if confidence < threshold:
            continue

        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))

        detections.append({
            'class_id':   class_id,
            'class_name': CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else 'unknown',
            'confidence': float(confidence),
            'box':        [x1, y1, x2, y2]
        })

    return detections

def draw_detections(frame, detections):
    """
    Draw bounding boxes and labels on frame
    frame = original image
    detections = list of detection dicts
    """
    for det in detections:
        x1, y1, x2, y2 = det['box']
        class_id = det['class_id']
        label    = f"{det['class_name']}: {det['confidence']:.0%}"
        color    = COLORS[class_id % len(COLORS)]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        # (x1,y1) = top-left corner
        # (x2,y2) = bottom-right corner
        # color = BGR color tuple
        # 2 = line thickness

        # Draw label background
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            frame,
            (x1, y1 - text_h - 10),
            (x1 + text_w, y1),
            color, -1
            # -1 = filled rectangle (background for text)
        )

        # Draw label text
        cv2.putText(
            frame, label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,    # font scale
            (255, 255, 255),  # white text
            2       # thickness
        )

    return frame

# ════════════════════════════════════════════════════════
# Choose what to run — uncomment ONE option below
# ════════════════════════════════════════════════════════

# ── Option A: Run on a single image ───────────────────────
def run_on_image(image_path):
    print(f"\nProcessing image: {image_path}")

    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Could not load image: {image_path}")
        return

    orig_shape = frame.shape

    # Preprocess
    input_tensor = preprocess(frame)

    # Run inference
    start = time.time()
    outputs = session.run(None, {input_name: input_tensor})
    inference_time = (time.time() - start) * 1000
    print(f"Inference time: {inference_time:.1f}ms")

    # Postprocess
    detections = postprocess(outputs, orig_shape)
    print(f"Detections found: {len(detections)}")
    for det in detections:
        print(f"  {det['class_name']}: {det['confidence']:.1%}")

    # Draw results
    result = draw_detections(frame.copy(), detections)

    # Save result
    output_path = image_path.replace('.jpg', '_result.jpg')
    cv2.imwrite(output_path, result)
    print(f"✅ Result saved: {output_path}")

    # Show result window
    cv2.imshow("Medical Room Detection", result)
    cv2.waitKey(0)
    # waitKey(0) = wait until any key is pressed
    cv2.destroyAllWindows()


# ── Option B: Run on a video file ─────────────────────────
def run_on_video(video_path):
    print(f"\nProcessing video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    # VideoCapture = opens video file for reading

    # Get video properties
    fps    = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps}fps | {total} frames")

    # Setup video writer for saving output
    output_path = video_path.replace('.mp4', '_result.mp4')
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )

    frame_count = 0
    while True:
        ret, frame = cap.read()
        # ret = True if frame was read successfully
        # frame = the actual image

        if not ret:
            break
        # Break when video ends

        # Process every frame
        input_tensor = preprocess(frame)
        outputs      = session.run(None, {input_name: input_tensor})
        detections   = postprocess(outputs, frame.shape)
        result       = draw_detections(frame.copy(), detections)

        # Add frame counter and FPS
        cv2.putText(result, f"Frame: {frame_count}/{total}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # Write to output video
        writer.write(result)

        # Show live preview
        cv2.imshow("Medical Room Detection", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        # Press 'q' to quit

        frame_count += 1
        if frame_count % 50 == 0:
            print(f"Processed {frame_count}/{total} frames")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"✅ Result saved: {output_path}")


# ── Option C: Run on live webcam ──────────────────────────
def run_on_webcam():
    print("\nStarting webcam...")

    cap = cv2.VideoCapture(0)
    # 0 = default webcam
    # 1 = second webcam if available

    if not cap.isOpened():
        print("❌ Could not open webcam!")
        return

    print("✅ Webcam opened! Press 'q' to quit")

    fps_list = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        start        = time.time()
        input_tensor = preprocess(frame)
        outputs      = session.run(None, {input_name: input_tensor})
        detections   = postprocess(outputs, frame.shape)
        result       = draw_detections(frame.copy(), detections)
        fps          = 1 / (time.time() - start)
        fps_list.append(fps)

        # Show FPS on screen
        cv2.putText(result, f"FPS: {fps:.1f}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (0, 255, 0), 2)

        # Show detection count
        cv2.putText(result, f"Detections: {len(detections)}",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (0, 255, 0), 2)

        cv2.imshow("Medical Room Detection - Live", result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    avg_fps = sum(fps_list) / len(fps_list)
    print(f"✅ Average FPS: {avg_fps:.1f}")


# ── RUN YOUR CHOICE ───────────────────────────────────────
if __name__ == "__main__":

    # ✅ OPTION A: Single image
    # run_on_image("/home/bhavya_jain/mask_R-CNN/datasets/test/frame_000001_jpg.rf.780dbb187f9bdfd7c4e69fcbf3f44894.jpg")

    # ✅ OPTION B: Video file (uncomment to use)
    # run_on_video("/home/bhavya_jain/Downloads/video_data_detection/video_data_detection/stream_0/session_2026-06-24_09-49-25/raw_video.mp4")

    # ✅ OPTION C: Live webcam (uncomment to use)
    run_on_webcam()