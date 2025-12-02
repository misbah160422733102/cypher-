from flask import Flask, Response, jsonify, send_file, request
import cv2
import numpy as np
from datetime import datetime
import threading
import time
import os
from collections import defaultdict
import pygame  # For alarm sound

app = Flask(__name__)

# Create directories for saving images and logs
os.makedirs("image_logs", exist_ok=True)

# Initialize pygame for audio
try:
    pygame.mixer.init()
    print("✅ Pygame audio initialized")
except Exception as e:
    print(f"❌ Pygame audio init failed: {e}")

# Load alarm sound
def load_alarm_sound():
    """Load alarm sound file"""
    try:
        sound_files = [
            "alarm.mp3", "alert.mp3", "beep.mp3", "warning.mp3",
            "red-alert_nuclear_buzzer-99741.mp3",
            "./red-alert_nuclear_buzzer-99741.mp3", 
            "mujahid_app/red-alert_nuclear_buzzer-99741.mp3"
        ]
        for sound_file in sound_files:
            if os.path.exists(sound_file):
                sound = pygame.mixer.Sound(sound_file)
                print(f"🔊 Alarm sound loaded: {sound_file}")
                return sound
        print("❌ No alarm sound file found - using system beep")
        return None
    except Exception as e:
        print(f"❌ Error loading alarm sound: {e}")
        return None

alarm_sound = load_alarm_sound()

# Alarm system
class AlarmSystem:
    def __init__(self):
        self.alarm_active = False
        self.alarm_enabled = True
        self.last_alarm_time = 0
        self.alarm_cooldown = 5  # seconds between alarms

    def trigger_alarm(self):
        if not self.alarm_enabled:
            return False
        current_time = time.time()
        if current_time - self.last_alarm_time < self.alarm_cooldown:
            return False
        try:
            if alarm_sound:
                def play_sound():
                    try:
                        alarm_sound.play()
                        print("🚨 INTRUDER ALARM TRIGGERED!")
                    except Exception as e:
                        print(f"❌ Error playing alarm sound: {e}")
                threading.Thread(target=play_sound, daemon=True).start()
            else:
                print("\a")
                print("🚨 INTRUDER ALARM TRIGGERED! (System beep)")
            self.alarm_active = True
            self.last_alarm_time = current_time
            return True
        except Exception as e:
            print(f"❌ Error triggering alarm: {e}")
            return False

    def stop_alarm(self):
        try:
            pygame.mixer.stop()
            self.alarm_active = False
            print("🔇 Alarm stopped")
            return True
        except Exception as e:
            print(f"❌ Error stopping alarm: {e}")
            return False

# Image capture
class ImageCapture:
    def __init__(self):
        self.images_saved = 0
        self.captured_images = []

    def capture_image(self, frame, detection_info):
        os.makedirs("image_logs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"detection_{timestamp}.jpg"
        filepath = os.path.join("image_logs", filename)
        success = cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if success:
            image_entry = {
                'filename': filename,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'detection_type': detection_info['type'],
                'label': detection_info['label'],
                'confidence': float(detection_info['confidence']),
                'distance': detection_info['distance'],
                'track_id': detection_info.get('track_id', 'N/A'),
                'full_path': filepath
            }
            self.captured_images.append(image_entry)
            self.images_saved += 1
            return image_entry
        return None

# Object tracking
class ObjectTracker:
    def __init__(self):
        self.tracked_objects = {}
        self.next_id = 1
        self.max_disappeared = 15
        self.disappeared = defaultdict(int)

    def update(self, detections):
        current_tracks = {}
        for obj_id in list(self.tracked_objects.keys()):
            self.disappeared[obj_id] += 1
        for detection in detections:
            bbox = detection['bbox']
            center_x = (bbox[0] + bbox[2]) // 2
            center_y = (bbox[1] + bbox[3]) // 2
            matched_id = None
            min_distance = float('inf')
            for obj_id, obj_data in self.tracked_objects.items():
                last_center = obj_data['last_center']
                distance = np.sqrt((center_x - last_center[0])**2 + (center_y - last_center[1])**2)
                if distance < 150 and detection['label'] == obj_data['label']:
                    if distance < min_distance:
                        min_distance = distance
                        matched_id = obj_id
            if matched_id is not None:
                self.tracked_objects[matched_id].update({
                    'bbox': bbox,
                    'last_center': (center_x, center_y),
                    'confidence': detection['confidence'],
                    'distance': detection['distance'],
                    'last_seen': time.time()
                })
                self.disappeared[matched_id] = 0
                current_tracks[matched_id] = self.tracked_objects[matched_id]
            else:
                obj_id = self.next_id
                self.tracked_objects[obj_id] = {
                    'id': obj_id,
                    'label': detection['label'],
                    'type': detection['type'],
                    'bbox': bbox,
                    'last_center': (center_x, center_y),
                    'confidence': detection['confidence'],
                    'distance': detection['distance'],
                    'first_seen': time.time(),
                    'last_seen': time.time()
                }
                self.disappeared[obj_id] = 0
                current_tracks[obj_id] = self.tracked_objects[obj_id]
                self.next_id += 1
        for obj_id in list(self.tracked_objects.keys()):
            if self.disappeared[obj_id] > self.max_disappeared:
                del self.tracked_objects[obj_id]
                del self.disappeared[obj_id]
        return current_tracks

# Detector
class CustomDetector:
    def __init__(self, model_path=r"C:\Users\misbah uddin\OneDrive\Desktop\runs\detect\intruder_detector_v2\weights\best.pt"):
        self.model_path = model_path
        self.camera = None
        self.yolo_model = None
        self.detections = []
        self.active_friendly = 0
        self.active_suspicious = 0
        self.active_intruders = 0
        self.model_loaded = False
        self._setup_camera()
        self._setup_yolo_model()
        self.alarm_system = AlarmSystem()
        self.object_tracker = ObjectTracker()
        self.image_capture = ImageCapture()
        self.captured_tracks = set()
        self.alarmed_tracks = set()
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # ... Keep all detection, face detection, process_detections, draw_detections, etc. methods as-is
    # Just remove any ESP32/servo references

# Initialize detector
detector = CustomDetector()

# Flask routes (keep your previous routes for video feed, alarm control, image management, etc.)
