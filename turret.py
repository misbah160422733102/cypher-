import cv2
import serial
import time
import numpy as np

class FaceTracker:
    def __init__(self, serial_port='COM3', baudrate=115200):  # Change COM3 to your port
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Load face cascade
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Initialize serial communication
        try:
            self.ser = serial.Serial(serial_port, baudrate, timeout=1)
            time.sleep(2)  # Wait for Arduino to initialize
            print(f"Connected to Arduino on {serial_port}")
        except Exception as e:
            print(f"Serial connection failed: {e}")
            self.ser = None
        
        # Tracking parameters
        self.tracking = False
        
    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces
    
    def get_largest_face(self, faces):
        if len(faces) == 0:
            return None
        
        # Return the largest face (by area)
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        return largest_face
    
    def send_coordinates(self, x, y):
        if self.ser and self.ser.is_open:
            # Send coordinates as "X,Y\n"
            data = f"{x},{y}\n"
            self.ser.write(data.encode())
    
    def run(self):
        print("Starting face tracking... Press 'q' to quit, 't' to toggle tracking")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Flip frame horizontally if camera is mirrored
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            faces = self.detect_faces(frame)
            
            if len(faces) > 0:
                # Get largest face
                x, y, w, h = self.get_largest_face(faces)
                
                # Calculate face center
                face_center_x = x + w // 2
                face_center_y = y + h // 2
                
                # Draw rectangle and center point
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(frame, (face_center_x, face_center_y), 5, (0, 0, 255), -1)
                cv2.circle(frame, (320, 240), 3, (255, 0, 0), -1)  # Camera center
                
                # Send coordinates to Arduino if tracking is enabled
                if self.tracking:
                    self.send_coordinates(face_center_x, face_center_y)
                    status = "TRACKING"
                else:
                    self.send_coordinates(-1, -1)  # Stop signal
                    status = "DETECTED (Not Tracking)"
                
                # Display status
                cv2.putText(frame, f"Face {status}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                # No faces detected
                self.send_coordinates(-1, -1)  # Stop signal
                cv2.putText(frame, "No Face Detected", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display frame
            cv2.imshow('Face Tracking', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('t'):
                self.tracking = not self.tracking
                print(f"Tracking: {self.tracking}")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        if self.ser:
            self.ser.close()

if __name__ == "__main__":
    tracker = FaceTracker()
    tracker.run()