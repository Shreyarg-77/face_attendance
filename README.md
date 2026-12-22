# AI-Based Face Recognition Attendance System

An automated attendance management system developed using **Python, Flask, and OpenCV** to identify students through facial recognition and record attendance, reducing manual effort.

## 🚀 Features

- Student registration and facial data collection.
- Face detection and recognition using OpenCV.
- Automated attendance marking.
- Admin dashboard for managing students and attendance.
- Attendance record management.
- QR code generation.
- PostgreSQL database integration.

## 🛠️ Tech Stack

- **Backend:** Python, Flask
- **Computer Vision:** OpenCV, Haar Cascade, ORB
- **Database:** PostgreSQL, Flask-SQLAlchemy
- **Frontend:** HTML, CSS, JavaScript
- **Other:** QR Code Generation

## 📂 Project Structure

```text
face_attendance/
├── models/
├── static/
├── templates/
├── app.py
├── fix_db.py
├── generate_qr.py
├── requirements.txt
├── packages.txt
├── Procfile
└── Dockerfile
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/Shreya97-7/face_attendance.git
cd face_attendance
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure PostgreSQL**

Set up your database and configure the database connection details.

**5. Run the application**

```bash
python app.py
```

## 🔮 Future Enhancements

- Improved recognition accuracy.
- Attendance analytics and visual reports.
- Enhanced dashboard functionality.
- Cloud deployment and scalability.

## 👩‍💻 Author

**Shreya**

[GitHub Profile](https://github.com/Shreya97-7)

⭐ If you find this project useful, consider giving it a star!
