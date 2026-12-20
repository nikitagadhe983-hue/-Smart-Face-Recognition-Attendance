# Smart Face Recognition Attendance System

A Python-based attendance management system that uses face recognition technology to identify registered individuals and record their attendance.

## About the Project

The Smart Face Recognition Attendance System is designed to make attendance recording easier through computer vision. It uses a webcam to capture faces and an LBPH face recognition model to identify registered users.

## Features

- Face detection using OpenCV Haar Cascade.
- Face recognition using the LBPH algorithm.
- Webcam-based face recognition.
- Attendance records stored in CSV files.
- Automatic attendance date tracking.
- Voice feedback support using pyttsx3.

## Technologies Used

- Python
- OpenCV (opencv-contrib-python)
- NumPy
- pyttsx3
- CSV

## Project Structure

```text
Smart-Face-Recognition-Attendance/
│
├── face.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** Personal face datasets, attendance records, and trained model files are stored locally and are excluded from this public repository.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nikitagadhe983-hue/-Smart-Face-Recognition-Attendance.git
```

### 2. Open the project folder

```bash
cd -Smart-Face-Recognition-Attendance
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python face.py
```

## Privacy Notice

This repository does not include personal face images, attendance records, or trained recognition model files. These files should be maintained locally.

## Author

**Nikita Gadhe**

BCA Student | Aspiring Full Stack Developer | AI Enthusiast

GitHub: https://github.com/nikitagadhe983-hue

---

⭐ If you find this project interesting, feel free to explore the repository!