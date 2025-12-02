from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("C:/qUsers/misbah uddin/runs/detect/train2/weights/best.pt")

CALIBRATION_K = 10.0  # Example calibration constant

def estimate_distance_meters(bbox_height):
    if bbox_height > 0:
        return CALIBRATION_K / bbox_height
    else:
        return None

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox_height = y2 - y1

            distance_m = estimate_distance_meters(bbox_height)

            if distance_m:
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Put distance text on frame
                cv2.putText(frame, f"{distance_m:.2f} m", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                print(f"Estimated Distance: {distance_m:.2f} meters")

    cv2.imshow("YOLO Detection with Distance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()