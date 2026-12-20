import cv2
import os
import csv
import numpy as np
import pyttsx3
from datetime import datetime
import getpass
import time
import zipfile
import threading
import queue

# =================== SETTINGS =====================
DATASET_PATH = "dataset"
TRAINER_FILE = "trainer.yml"
LABEL_FILE = "labels.txt"
ATTENDANCE_FILE = None
late_display = {}

STUDENT_TIME = "09:00"  # Default on-time for students
EMPLOYEE_TIME = "09:30"  # Default on-time for employees

CONF_THRESHOLD = 50  # Lower = stricter recognition
MIN_FACE_AREA = 7000  # Minimum face size to detect
GRACE_MINUTES = 5  # Grace period before marking late

# ==================== VOICE ENGINE (QUEUE-BASED) =====================
voice_queue = queue.Queue()
voice_thread_running = False

def voice_worker():
    """Background thread that processes voice commands"""
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    voices = engine.getProperty('voices')
    if voices and len(voices) > 1:
        engine.setProperty('voice', voices[1].id)
    
    while True:
        message = voice_queue.get()
        if message is None:  # Stop signal
            break
        try:
            engine.say(message)
            engine.runAndWait()
        except Exception as e:
            print(f"Voice error: {e}")
        voice_queue.task_done()
    
    engine.stop()

def start_voice_thread():
    """Start the voice worker thread"""
    global voice_thread_running
    if not voice_thread_running:
        t = threading.Thread(target=voice_worker, daemon=True)
        t.start()
        voice_thread_running = True

def speak_async(message):
    """Add message to voice queue"""
    start_voice_thread()
    voice_queue.put(message)

def stop_voice_engine():
    """Stop the voice engine gracefully"""
    voice_queue.put(None)

# ===================== LOAD ROLES =====================
def load_person_roles(csv_file="person_roles.csv"):
    """Load student/employee roles from CSV"""
    roles = {}
    if not os.path.exists(csv_file):
        print(f"⚠️ {csv_file} not found. Creating sample file...")
        with open(csv_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "role", "on_time"])
            writer.writeheader()
            writer.writerow({"name": "John", "role": "student", "on_time": "09:00"})
            writer.writerow({"name": "Sarah", "role": "employee", "on_time": "09:30"})
        print(f"✅ Sample {csv_file} created. Please update with actual names.")
        return roles
    
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            roles[row["name"]] = {
                "role": row.get("role", "student"),
                "on_time": row.get("on_time", STUDENT_TIME if row.get("role") == "student" else EMPLOYEE_TIME)
            }
    return roles

PERSON_TYPE = load_person_roles()

# ===================== FACE CASCADE =====================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if face_cascade.empty():
    print("❌ Error: Could not load face cascade classifier")
    exit()

# ===================== CAPTURE FACES =====================
def capture_faces():
    """Capture face images for training"""
    name = input("Enter Name: ").strip()
    if not name:
        print("❌ Name cannot be empty")
        return
    
    path = os.path.join(DATASET_PATH, name)
    os.makedirs(path, exist_ok=True)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("❌ Camera not accessible")
        return
    
    count = 0
    print("📸 Press Q to stop capturing (Target: 40 images)")
    print("💡 Tip: Move your face slightly for better training")

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("❌ Failed to read from camera")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                if w * h < MIN_FACE_AREA:
                    continue
                count += 1
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (200, 200))
                cv2.imwrite(f"{path}/{count}.jpg", face_img)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Display progress
            cv2.putText(frame, f"Captured: {count}/40", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Capture Faces", frame)
            
            if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')] or count >= 40:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
    
    if count > 0:
        print(f"✅ Face capture completed: {count} images saved for {name}")
        
        # Ask to add to person_roles.csv
        role = input("Enter role (student/employee) [default: student]: ").strip().lower()
        if role not in ["student", "employee"]:
            role = "student"
        
        on_time = input(f"Enter on-time (HH:MM) [default: {STUDENT_TIME if role == 'student' else EMPLOYEE_TIME}]: ").strip()
        if not on_time:
            on_time = STUDENT_TIME if role == "student" else EMPLOYEE_TIME
        
        # Update person_roles.csv
        file_exists = os.path.exists("person_roles.csv")
        with open("person_roles.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "role", "on_time"])
            if not file_exists:
                writer.writeheader()
            writer.writerow({"name": name, "role": role, "on_time": on_time})
        
        print(f"✅ {name} added to database as {role} (on-time: {on_time})")
    else:
        print("❌ No faces captured")

# ===================== TRAIN MODEL =====================
def train_model():
    """Train face recognition model"""
    if not os.path.exists(DATASET_PATH):
        print("❌ Dataset folder not found")
        print("💡 Use Option 1 to capture faces first")
        return
    
    dataset_folders = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
    if not dataset_folders:
        print("❌ Dataset is empty")
        print("💡 Use Option 1 to capture faces first")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, labels = [], []
    label_map = {}
    current_id = 0

    print("🔄 Training model...")
    for name in sorted(dataset_folders):
        person_path = os.path.join(DATASET_PATH, name)
        if not os.path.isdir(person_path):
            continue
        
        label_map[current_id] = name
        image_count = 0
        
        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (200, 200))
            faces.append(img)
            labels.append(current_id)
            image_count += 1
        
        print(f"  ✓ Loaded {image_count} images for {name}")
        current_id += 1

    if len(faces) == 0:
        print("❌ No valid images found in dataset")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save(TRAINER_FILE)

    with open(LABEL_FILE, "w") as f:
        for i, n in label_map.items():
            f.write(f"{i},{n}\n")

    print(f"✅ Model trained successfully with {len(faces)} images from {current_id} people")

# ===================== LATE CHECK =====================
def check_late(name, announced):
    """Check if person is late and announce"""
    person_info = PERSON_TYPE.get(name)
    
    if person_info:
        on_time = person_info.get("on_time", STUDENT_TIME)
        role = person_info.get("role", "student")
    else:
        on_time = STUDENT_TIME
        role = "student"

    fmt = "%H:%M"
    now = datetime.now()
    
    try:
        on_time_dt = datetime.strptime(on_time, fmt).replace(
            year=now.year, month=now.month, day=now.day
        )
    except ValueError:
        print(f"⚠️ Invalid time format for {name}: {on_time}")
        return
    
    late_minutes = int((now - on_time_dt).total_seconds() / 60)

    # Not late if within grace period or early
    if late_minutes <= GRACE_MINUTES or late_minutes < 0:
        if name not in announced:
          print(f"✅ {name} marked present (on-time)")
          speak_async(f"{name} present")
          announced.add(name)
        return

    # Announce late
    if name not in announced:
        h, m = divmod(late_minutes, 60)
        
        if h > 0:
            late_msg = f"Attention. {name} is late by {h} hour{'s' if h > 1 else ''} and {m} minute{'s' if m != 1 else ''}."
            display_msg = f"LATE: {h}h {m}m"
        else:
            late_msg = f"Attention. {name} is late by {m} minute{'s' if m != 1 else ''}."
            display_msg = f"LATE: {m}m"
        
        print(f"⏰ {name} is LATE by {h}h {m}m (expected: {on_time})")
        speak_async(late_msg)
        late_display[name] = display_msg
    announced.add(name)

# ===================== ATTENDANCE FILE =====================
def create_attendance_file(file_name):
    """Create attendance CSV file with headers"""
    if not os.path.exists(file_name):
        with open(file_name, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Role", "DateTime", "Status"])

# ===================== RECOGNITION =====================
def recognize_faces():
    """Real-time face recognition and attendance marking"""
    global ATTENDANCE_FILE
    PERSON_TYPE=load_person_roles()
    
    # Validation
    if not os.path.exists(TRAINER_FILE) or not os.path.exists(LABEL_FILE):
        print("❌ Model not trained")
        print("💡 Use Option 2 to train the model first")
        return

    # Load model
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)

    # Load labels
    labels = {}
    with open(LABEL_FILE) as f:
        for line in f:
            i, n = line.strip().split(",")
            labels[int(i)] = n

    # Open camera
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("❌ Camera not accessible")
        return
    
    # Setup attendance file
    current_day = datetime.now().strftime("%Y-%m-%d")
    os.makedirs("attendance", exist_ok=True)

    ATTENDANCE_FILE = f"attendance/attendance_{current_day}.csv"
    create_attendance_file(ATTENDANCE_FILE)

    marked_today = set()
    announced = set()
    late_display.clear()
    unknown_voice_time = 0
    
    print("\n" + "="*50)
    print("🎥 ATTENDANCE SYSTEM STARTED")
    print("="*50)
    print("📅 Date:", current_day)
    print("⌚ Current Time:", datetime.now().strftime("%H:%M:%S"))
    print("🔴 Press 'Q' to stop")
    print("="*50 + "\n")
    
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("❌ Camera read failed")
                break

            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 6, minSize=(100, 100))

            for (x, y, w, h) in faces:
                if w * h < MIN_FACE_AREA:
                    continue

                # Recognize face
                face_img = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                id, conf = recognizer.predict(face_img)

                if conf < CONF_THRESHOLD and id in labels:
                    name = labels[id]
                    color = (0, 255, 0)
                    
                    # Mark attendance
                    if name not in marked_today:
                        person_info = PERSON_TYPE.get(name, {})
                        role = person_info.get("role", "student")
                        on_time = person_info.get("on_time", STUDENT_TIME)
                        
                        # Calculate status
                        now = datetime.now()
                        try:
                            on_time_dt = datetime.strptime(on_time, "%H:%M").replace(
                                year=now.year, month=now.month, day=now.day
                            )
                            late_minutes = int((now - on_time_dt).total_seconds() / 60)
                            status = "On-Time" if late_minutes <= GRACE_MINUTES else f"Late ({late_minutes}m)"
                        except:
                            status = "Present"
                        
                        # Write to CSV
                        with open(ATTENDANCE_FILE, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                name, 
                                role,
                                now.strftime("%Y-%m-%d %H:%M:%S"),
                                status
                            ])
                        
                        marked_today.add(name)
                        check_late(name, announced)
                else:
                    name = "Unknown"
                    color = (0, 0, 255)

                    # Announce unknown person (throttled)
                    if time.time() - unknown_voice_time > 30:
                        speak_async("Unknown person detected")
                        unknown_voice_time = time.time()

                # Draw rectangle and labels
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, name, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                cv2.putText(frame, f"conf:{int(conf)}", (x, y+h+25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Display late status
                if name in late_display:
                    cv2.putText(frame, late_display[name], (x, y+h+50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Display info
            cv2.putText(frame, f"Attendance: {len(marked_today)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, datetime.now().strftime("%H:%M:%S"), (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow("Attendance System - Press Q to Exit", frame)
            
            if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
                break

    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        stop_voice_engine()
        time.sleep(0.5)  # Wait for voice to finish
        
        print("\n" + "="*50)
        print("📊 ATTENDANCE SUMMARY")
        print("="*50)
        print(f"Total Present: {len(marked_today)}")
        if marked_today:
            print("Present:", ", ".join(sorted(marked_today)))
        print("="*50 + "\n")
        
        if ATTENDANCE_FILE and os.path.exists(ATTENDANCE_FILE):
            zip_attendance_file(ATTENDANCE_FILE)

# ===================== ADMIN LOGIN =====================
def admin_login():
    """Simple admin authentication"""
    print("\n🔐 ADMIN LOGIN")
    username = input("Username: ")
    password = getpass.getpass("Password: ")
    
    if username == "admin" and password == "admin123":
        print("✅ Access Granted")
        return True
    
    print("❌ Access Denied")
    return False

# ===================== ZIP ATTENDANCE =====================
def zip_attendance_file(file_path):
    """Compress attendance file"""
    if not os.path.exists(file_path):
        return
    
    zip_path = file_path.replace(".csv", ".zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(file_path, os.path.basename(file_path))
    
    print(f"✅ Attendance saved and zipped: {zip_path}")

# ===================== VIEW ATTENDANCE =====================
def view_attendance():
    """View attendance records"""
    if not os.path.exists("attendance"):
        print("❌ No attendance records found")
        return
    
    files = sorted([f for f in os.listdir("attendance") if f.endswith('.csv')])
    if not files:
        print("❌ No attendance records found")
        return
    
    print("\n📋 AVAILABLE ATTENDANCE RECORDS:")
    print("="*50)
    for i, f in enumerate(files, 1):
        print(f"{i}. {f}")
    print("="*50)
    
    choice = input("\nEnter file number to view (or 0 to cancel): ")
    try:
        choice = int(choice)
        if choice == 0:
            return
        if 1 <= choice <= len(files):
            file_path = os.path.join("attendance", files[choice-1])
            print(f"\n📄 {files[choice-1]}")
            print("="*50)
            with open(file_path, 'r') as f:
                print(f.read())
            print("="*50)
        else:
            print("❌ Invalid choice")
    except ValueError:
        print("❌ Invalid input")

# ===================== DELETE PERSON =====================
def delete_person():
    """Delete a person from dataset"""
    if not os.path.exists(DATASET_PATH) or not os.listdir(DATASET_PATH):
        print("❌ Dataset is empty")
        return
    
    people = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    
    print("\n🗑️ DELETE PERSON FROM DATABASE")
    print("="*50)
    for i, name in enumerate(people, 1):
        print(f"{i}. {name}")
    print("="*50)
    
    choice = input("\nEnter person number to delete (or 0 to cancel): ")
    try:
        choice = int(choice)
        if choice == 0:
            return
        if 1 <= choice <= len(people):
            name = people[choice-1]
            confirm = input(f"⚠️ Delete {name}? This cannot be undone! (yes/no): ")
            if confirm.lower() == "yes":
                import shutil
                shutil.rmtree(os.path.join(DATASET_PATH, name))
                print(f"✅ {name} deleted from dataset")
                print("⚠️ Please retrain the model (Option 2)")
            else:
                print("❌ Deletion cancelled")
        else:
            print("❌ Invalid choice")
    except ValueError:
        print("❌ Invalid input")

# ===================== MAIN MENU =====================
def main_menu():
    """Display main menu"""
    while True:
        print("\n" + "="*50)
        print("🎓 FACE RECOGNITION ATTENDANCE SYSTEM")
        print("="*50)
        print("1. 📸 Capture New Face")
        print("2. 🔄 Train Model")
        print("3. 🎥 Start Attendance")
        print("4. 📋 View Attendance Records")
        print("5. 🗑️ Delete Person")
        print("6. ⚙️ Settings")
        print("7. ❌ Exit")
        print("="*50)
        
        choice = input("Enter your choice: ").strip()
        
        if choice == "1":
            capture_faces()
        elif choice == "2":
            train_model()
        elif choice == "3":
            if admin_login():
                recognize_faces()
        elif choice == "4":
            view_attendance()
        elif choice == "5":
            delete_person()
        elif choice == "6":
            settings_menu()
        elif choice == "7":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please try again.")

# ===================== SETTINGS MENU =====================
def settings_menu():
    """Settings configuration"""
    global STUDENT_TIME, EMPLOYEE_TIME, CONF_THRESHOLD, MIN_FACE_AREA, GRACE_MINUTES
    
    while True:
        print("\n" + "="*50)
        print("⚙️ SETTINGS")
        print("="*50)
        print(f"1. Student On-Time: {STUDENT_TIME}")
        print(f"2. Employee On-Time: {EMPLOYEE_TIME}")
        print(f"3. Confidence Threshold: {CONF_THRESHOLD}")
        print(f"4. Minimum Face Area: {MIN_FACE_AREA}")
        print(f"5. Grace Period (minutes): {GRACE_MINUTES}")
        print("6. Back to Main Menu")
        print("="*50)
        
        choice = input("Enter your choice: ").strip()
        
        if choice == "1":
            new_time = input(f"Enter new student on-time (HH:MM) [{STUDENT_TIME}]: ").strip()
            if new_time:
                STUDENT_TIME = new_time
                print(f"✅ Student on-time updated to {STUDENT_TIME}")
        elif choice == "2":
            new_time = input(f"Enter new employee on-time (HH:MM) [{EMPLOYEE_TIME}]: ").strip()
            if new_time:
                EMPLOYEE_TIME = new_time
                print(f"✅ Employee on-time updated to {EMPLOYEE_TIME}")
        elif choice == "3":
            try:
                new_conf = int(input(f"Enter confidence threshold (0-100) [{CONF_THRESHOLD}]: "))
                CONF_THRESHOLD = new_conf
                print(f"✅ Confidence threshold updated to {CONF_THRESHOLD}")
            except ValueError:
                print("❌ Invalid input")
        elif choice == "4":
            try:
                new_area = int(input(f"Enter minimum face area [{MIN_FACE_AREA}]: "))
                MIN_FACE_AREA = new_area
                print(f"✅ Minimum face area updated to {MIN_FACE_AREA}")
            except ValueError:
                print("❌ Invalid input")
        elif choice == "5":
            try:
                new_grace = int(input(f"Enter grace period in minutes [{GRACE_MINUTES}]: "))
                GRACE_MINUTES = new_grace
                print(f"✅ Grace period updated to {GRACE_MINUTES} minutes")
            except ValueError:
                print("❌ Invalid input")
        elif choice == "6":
            break
        else:
            print("❌ Invalid choice")

# ===================== PROGRAM START =====================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 INITIALIZING ATTENDANCE SYSTEM")
    print("="*50)
    
    # Create necessary directories
    os.makedirs(DATASET_PATH, exist_ok=True)
    os.makedirs("attendance", exist_ok=True)
    
    print("✅ System Ready")
    
    # Start main menu
    main_menu()