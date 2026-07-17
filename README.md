# 🔒 Secure File & Folder Locker with AI Integration

A highly secure, Python-based application that encrypts files and folders using **AES-256 encryption**, and controls access using **Face Recognition (OpenCV)**, **Password Strength Analysis (scikit-learn)**, and **Anomaly Detection (Isolation Forest)**.

This project is fully modular, follows SOLID principles, and includes **two user interfaces**: a desktop GUI (Tkinter) and a web app (Streamlit).

---

## ✨ Features

1. **File & Folder Encryption**: Select any file or folder to encrypt securely using the `cryptography` library (Fernet/AES-256).
2. **Password Security**: Prompts for a password, hashes it securely using `hashlib` (PBKDF2-HMAC-SHA256), and stores it safely.
3. **Face Recognition Authentication (AI)**: Uses OpenCV's LBPH algorithm to recognize authorized users via webcam or uploaded images before allowing decryption.
4. **Anomaly Detection (AI)**: Uses `sklearn` (Isolation Forest) to analyze access logs and flag suspicious activities (e.g., unusual access times).
5. **Password Strength Checker (AI)**: Uses a trained Logistic Regression model (or a heuristic fallback) to warn users if they set a weak password.
6. **Audit Logging**: Every successful and failed access attempt is logged to a JSON file for security audits.
7. **Two Interfaces**:
   - **Tkinter Desktop App** (`locker_tk.py`) – Full-featured GUI.
   - **Streamlit Web App** (`locker_streamlit.py`) – Modern web interface with browser camera support.

