# AI-Powered Passport Photo Validator

A Django-based web application that automates the validation of passport photos using advanced Computer Vision models. Designed as a complete dashboard, the platform evaluates image compliance metrics in real-time.

## Features

*   **Real-time AI Verification Dashboard:** An elegant, responsive Tailwind CSS UI for dragging, dropping, and analyzing photos.
*   **MediaPipe Head Pose Estimation:** Calculates Pitch and Yaw to ensure the subject is facing directly forward.
*   **DeepFace Deep Learning Analysis:** Automatically flags demographic attributes including Age, Gender, and Race from the image.
*   **Image Quality Assurance:**
    *   **Blur Detection:** Uses OpenCV's Laplacian variance to enforce sharpness and image clarity.
    *   **Brightness/Lighting:** Evaluates mean grayscale intensity to reject photos that are overly dark or artificially overexposed.
    *   **Single Face Requirement:** Detects and ensures exactly one human face is in the frame.
*   **Historical Database:** Preserves every scan attempt in an SQLite database, accessible from the UI's Recent Scans log.

## Tech Stack

*   **Backend:** Python, Django
*   **Computer Vision / AI:** OpenCV, Google MediaPipe, DeepFace (TensorFlow/Keras)
*   **Frontend:** HTML5, Tailwind CSS
*   **Database:** SQLite

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/gloriaglory/photo-validator.git
cd photo-validator
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate
```

### 3. Install Dependencies
```bash
# Make sure to install tensorflow and deepface inside your environment
pip install django opencv-python mediapipe deepface tf-keras
```

### 4. Apply Database Migrations
```bash
python manage.py makemigrations
python manage.py migrate
```

### 5. Start the Server
```bash
python manage.py runserver
```

Open a web browser and navigate to `http://localhost:8000/`.

**Note on initial boot:**
The first time you upload an image, DeepFace will automatically download the pre-trained weights for the age/gender/race modeling to your user's home directory. This may take a moment. Subsequent scans will compute instantly!
