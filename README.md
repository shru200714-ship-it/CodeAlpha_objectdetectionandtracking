# CodeAlpha_objectdetectionandtracking
!pip install ultralytics opencv-python deep_sort_realtime -q
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from google.colab.patches import cv2_imshow
from google.colab import files
model = YOLO("yolov8s.pt") 
tracker = DeepSort(max_age=30)
uploaded = files.upload()
video_path = list(uploaded.keys())[0]
cap = cv2.VideoCapture(video_path)
object_ids = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Initialize writer once frame size is known
    if out is None:
        out = cv2.VideoWriter(
            'output_tracked.mp4',
            fourcc,
            20.0,
            (frame.shape[1], frame.shape[0])
        )

    # YOLO detection
    results = model(frame, verbose=False)[0]

    detections = []

    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, conf, cls = r

        if conf > 0.4:
            detections.append([
                [x1, y1, x2 - x1, y2 - y1],
                conf,
                int(cls)
            ])

    # DeepSORT tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        ltrb = track.to_ltrb()
        x1, y1, x2, y2 = map(int, ltrb)

        object_ids.add(track_id)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Label
        cv2.putText(
            frame,
            f"ID: {track_id}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Show count
    cv2.putText(
        frame,
        f"Count: {len(object_ids)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # Save frame
    out.write(frame)

    # Display frame in Colab
    cv2_imshow(frame)

cap.release()
out.release()
cv2.destroyAllWindows()
