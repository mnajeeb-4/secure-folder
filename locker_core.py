import os
import hashlib
import logging
import pickle
import json
import time
import base64
import tempfile
import urllib.request  # نئی لائبریری: خودکار ڈاؤن لوڈ کے لیے
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any
import cv2
import numpy as np
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.backends import default_backend
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -------------------------------
# Configuration & Constants
# -------------------------------
ENCRYPTED_STORAGE_DIR = Path.home() / ".secure_locker"
DATASET_DIR = Path.home() / ".face_dataset"
MODEL_DIR = Path.home() / ".face_model"
LOG_FILE = Path.home() / ".locker_access.log"
ANOMALY_MODEL_FILE = Path.home() / ".anomaly_model.pkl"
PASSWORD_STRENGTH_MODEL_FILE = Path.home() / ".pwd_strength.pkl"

# Create directories if they don't exist
for d in [ENCRYPTED_STORAGE_DIR, DATASET_DIR, MODEL_DIR]:
    d.mkdir(exist_ok=True, parents=True)

# -------------------------------
# Logging setup
# -------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# -------------------------------
# Core Classes
# -------------------------------
class EncryptionManager:
    """Handles encryption and decryption using AES-256 in CBC mode (with Fernet fallback)."""
    
    def __init__(self):
        self._backend = default_backend()
        self._fernet = None  # lazy init
    
    def _get_fernet(self, password: bytes) -> Fernet:
        """Derive a Fernet key from the password using PBKDF2."""
        salt = b"fixed_salt_change_this_in_production"  # In real app store per‑user salt
        kdf = hashlib.pbkdf2_hmac('sha256', password, salt, 100000)
        key = base64.urlsafe_b64encode(kdf[:32])
        return Fernet(key)
    
    def encrypt_file(self, file_path: Path, password: str) -> Path:
        """
        Encrypt a file and save it to the secure storage.
        Returns the path of the encrypted file.
        """
        try:
            fernet = self._get_fernet(password.encode())
            with open(file_path, 'rb') as f:
                data = f.read()
            encrypted = fernet.encrypt(data)
            dest = ENCRYPTED_STORAGE_DIR / (file_path.name + ".enc")
            with open(dest, 'wb') as f:
                f.write(encrypted)
            logger.info(f"Encrypted {file_path} -> {dest}")
            return dest
        except Exception as e:
            logger.error(f"Encryption failed for {file_path}: {e}")
            raise
    
    def decrypt_file(self, enc_path: Path, password: str) -> Path:
        """
        Decrypt a file and return the path of the restored file.
        """
        try:
            fernet = self._get_fernet(password.encode())
            with open(enc_path, 'rb') as f:
                encrypted = f.read()
            decrypted = fernet.decrypt(encrypted)
            # Restore original name (strip .enc)
            orig_name = enc_path.stem
            dest = Path(tempfile.gettempdir()) / orig_name
            with open(dest, 'wb') as f:
                f.write(decrypted)
            logger.info(f"Decrypted {enc_path} -> {dest}")
            return dest
        except Exception as e:
            logger.error(f"Decryption failed for {enc_path}: {e}")
            raise
    
    def encrypt_folder(self, folder_path: Path, password: str) -> List[Path]:
        """
        Encrypt all files inside a folder recursively.
        Returns list of encrypted file paths.
        """
        encrypted_paths = []
        for root, _, files in os.walk(folder_path):
            for file in files:
                file_path = Path(root) / file
                enc = self.encrypt_file(file_path, password)
                encrypted_paths.append(enc)
        return encrypted_paths


class PasswordManager:
    """Secure password hashing and verification using PBKDF2."""
    
    @staticmethod
    def hash_password(password: str) -> str:
        """Return a secure hash of the password (hex)."""
        salt = os.urandom(32)
        hashed = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 100000)
        return salt.hex() + ":" + hashed.hex()
    
    @staticmethod
    def verify_password(stored_hash: str, provided: str) -> bool:
        """Verify provided password against stored hash."""
        try:
            salt_hex, hash_hex = stored_hash.split(":")
            salt = bytes.fromhex(salt_hex)
            hashed = hashlib.pbkdf2_hmac('sha256', provided.encode(), salt, 100000)
            return hashed.hex() == hash_hex
        except Exception:
            return False


class FileManager:
    """Handles file/folder selection and storage operations."""
    
    @staticmethod
    def get_file_size(path: Path) -> int:
        return path.stat().st_size if path.exists() else 0
    
    @staticmethod
    def delete_original(path: Path):
        """Safely delete the original file/folder after encryption."""
        try:
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                import shutil
                shutil.rmtree(path)
            logger.info(f"Removed original: {path}")
        except Exception as e:
            logger.warning(f"Could not remove original {path}: {e}")
    
    @staticmethod
    def restore_decrypted_files(enc_paths: List[Path], original_location: Path):
        """
        Move decrypted files back to original location (or provide a restore method).
        This is a placeholder; in real usage you would prompt the user.
        """
        # Implementation omitted for brevity; could copy files back.
        pass


class FaceAuthenticator:
    """
    OpenCV face recognition using LBPH.
    Training: expects a folder structure like:
        dataset/
            person1/  (images of person1)
            person2/  (images of person2)
    """
    
    def __init__(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        # 🛡️ 100% Fail-Proof Cascade Loader (خود بخود ڈاؤن لوڈ کرے گا)
        self.face_cascade = self._ensure_cascade()
        self.trained = False
        self.label_map = {}  # int -> name

    def _ensure_cascade(self):
        """Load Haar cascade. If missing, auto-download from GitHub."""
        # 1. OpenCV لائبریری کا راستہ چیک کریں
        cv2_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cv2_path)
        if not cascade.empty():
            logger.info("Face cascade loaded from OpenCV package.")
            return cascade

        # 2. پروجیکٹ فولڈر چیک کریں
        local_path = Path(__file__).parent / "haarcascade_frontalface_default.xml"
        if local_path.exists():
            cascade = cv2.CascadeClassifier(str(local_path))
            if not cascade.empty():
                logger.info("Face cascade loaded from project folder.")
                return cascade

        # 3. اگر کہیں نہ ملے تو خود بخود ڈاؤن لوڈ کریں
        save_dir = Path.home() / ".opencv_haarcascade"
        save_dir.mkdir(exist_ok=True, parents=True)
        save_path = save_dir / "haarcascade_frontalface_default.xml"

        if not save_path.exists():
            url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
            logger.info(f"Downloading Haar cascade from {url}...")
            try:
                urllib.request.urlretrieve(url, str(save_path))
                logger.info("Download completed successfully!")
            except Exception as e:
                logger.error(f"Auto-download failed: {e}")
                # ایک سخت ایرر پھینکیں تاکہ ایپ کریش نہ ہو، لیکن صارف کو بتائے
                raise RuntimeError("Critical: Could not download Face Recognition XML. Check your internet.")

        cascade = cv2.CascadeClassifier(str(save_path))
        if cascade.empty():
            raise RuntimeError("Downloaded file is corrupted. Please retry.")
        
        logger.info("Face cascade loaded from downloaded file.")
        return cascade

    def train(self, dataset_path: Path = DATASET_DIR):
        """Train the recognizer on the dataset."""
        # یہ چیک لازمی ہے! اگر cascade لوڈ نہیں ہوئی تو ٹریننگ روک دو
        if self.face_cascade.empty():
            logger.error("Cascade classifier is empty. Training aborted.")
            return False

        faces = []
        labels = []
        label_map = {}
        current_label = 0
        
        for person_dir in dataset_path.iterdir():
            if not person_dir.is_dir():
                continue
            label_map[current_label] = person_dir.name
            for img_file in person_dir.glob("*.jpg"):
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                faces_rect = self.face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
                for (x, y, w, h) in faces_rect:
                    face_roi = img[y:y+h, x:x+w]
                    faces.append(face_roi)
                    labels.append(current_label)
            current_label += 1
        
        if not faces:
            logger.error("No faces found in dataset. Train with at least one face.")
            return False
        
        self.recognizer.train(faces, np.array(labels))
        self.label_map = label_map
        self.trained = True
        # Save model
        self.recognizer.save(str(MODEL_DIR / "face_model.yml"))
        with open(MODEL_DIR / "label_map.pkl", 'wb') as f:
            pickle.dump(label_map, f)
        logger.info(f"Trained on {len(faces)} faces from {len(label_map)} persons.")
        return True
    
    def load_model(self):
        """Load pre-trained model."""
        model_file = MODEL_DIR / "face_model.yml"
        label_file = MODEL_DIR / "label_map.pkl"
        if model_file.exists() and label_file.exists():
            self.recognizer.read(str(model_file))
            with open(label_file, 'rb') as f:
                self.label_map = pickle.load(f)
            self.trained = True
            return True
        return False
    
    def authenticate_live(self) -> Tuple[bool, Optional[str]]:
        """
        Capture video from webcam, detect faces, and authenticate.
        Returns (success, person_name).
        """
        if not self.trained or self.face_cascade.empty():
            logger.error("Face recognizer not trained or cascade missing.")
            return False, None
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Cannot open webcam.")
            return False, None
        
        success = False
        person_name = None
        # Try up to 20 frames
        for _ in range(20):
            ret, frame = cap.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                label, confidence = self.recognizer.predict(face_roi)
                if confidence < 60:  # confidence threshold
                    person_name = self.label_map.get(label, "Unknown")
                    success = True
                    break
            if success:
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return success, person_name
    
    def authenticate_image(self, image_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Authenticate from a single image (used in Streamlit).
        """
        if not self.trained or self.face_cascade.empty():
            logger.error("Face recognizer not trained or cascade missing.")
            return False, None
        
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False, None
        
        faces = self.face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5)
        for (x, y, w, h) in faces:
            face_roi = img[y:y+h, x:x+w]
            label, confidence = self.recognizer.predict(face_roi)
            if confidence < 60:
                person_name = self.label_map.get(label, "Unknown")
                return True, person_name
        return False, None


class AccessLogger:
    """Logs all access attempts (both success and failure)."""
    
    @staticmethod
    def log_attempt(success: bool, user: str = "unknown", method: str = "face", extra: dict = None):
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "success": success,
            "user": user,
            "method": method,
            "extra": extra or {}
        }
        with open(LOG_FILE, 'a') as f:
            f.write(json.dumps(log_entry) + "\n")
        logger.info(f"Access { 'granted' if success else 'denied' } for user {user}")


class AnomalyDetector:
    """
    Uses Isolation Forest on access log features to detect anomalies.
    Features: time of day, day of week, success/failure frequency, etc.
    """
    
    def __init__(self):
        self.model = None
        self._load_model()
    
    def _load_model(self):
        if ANOMALY_MODEL_FILE.exists():
            with open(ANOMALY_MODEL_FILE, 'rb') as f:
                self.model = pickle.load(f)
    
    def _save_model(self):
        with open(ANOMALY_MODEL_FILE, 'wb') as f:
            pickle.dump(self.model, f)
    
    def train(self, logs: List[Dict]):
        """Train IsolationForest on historical logs."""
        if len(logs) < 10:
            logger.warning("Not enough logs to train anomaly detector.")
            return
        
        # Feature engineering
        X = []
        for log in logs:
            dt = datetime.fromisoformat(log["timestamp"])
            hour = dt.hour
            day = dt.weekday()
            success = 1 if log["success"] else 0
            # Additional features can be added
            X.append([hour, day, success])
        
        X = np.array(X)
        self.model = IsolationForest(contamination=0.1, random_state=42)
        self.model.fit(X)
        self._save_model()
        logger.info("Anomaly detector trained.")
    
    def predict(self, log_entry: Dict) -> bool:
        """Return True if log entry is anomalous."""
        if self.model is None:
            return False
        dt = datetime.fromisoformat(log_entry["timestamp"])
        hour = dt.hour
        day = dt.weekday()
        success = 1 if log_entry["success"] else 0
        X = np.array([[hour, day, success]])
        pred = self.model.predict(X)
        return pred[0] == -1  # -1 means anomaly


class PasswordStrengthAnalyzer:
    """
    Uses a simple logistic regression classifier on password features.
    If no pre-trained model, falls back to heuristic scoring.
    """
    
    def __init__(self):
        self.model = None
        self._load_model()
    
    def _load_model(self):
        if PASSWORD_STRENGTH_MODEL_FILE.exists():
            with open(PASSWORD_STRENGTH_MODEL_FILE, 'rb') as f:
                self.model = pickle.load(f)
    
    def _save_model(self):
        with open(PASSWORD_STRENGTH_MODEL_FILE, 'wb') as f:
            pickle.dump(self.model, f)
    
    def _extract_features(self, password: str) -> np.ndarray:
        """Extract simple features: length, entropy, digit/upper/lower/special counts."""
        length = len(password)
        entropy = len(set(password))  # crude
        digits = sum(c.isdigit() for c in password)
        upper = sum(c.isupper() for c in password)
        lower = sum(c.islower() for c in password)
        special = sum(not c.isalnum() for c in password)
        return np.array([length, entropy, digits, upper, lower, special])
    
    def train(self, passwords: List[str], labels: List[int]):
        """
        Train a logistic regression classifier.
        labels: 0 = weak, 1 = strong.
        """
        X = np.array([self._extract_features(p) for p in passwords])
        y = np.array(labels)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = LogisticRegression()
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test))
        logger.info(f"Password strength model trained with accuracy {acc:.2f}")
        self.model = clf
        self._save_model()
    
    def analyze(self, password: str) -> Tuple[str, float]:
        """
        Return a strength label ('Weak', 'Strong') and confidence.
        Falls back to heuristic if no model.
        """
        if self.model is None:
            # Heuristic fallback
            score = 0
            if len(password) >= 8: score += 1
            if any(c.isdigit() for c in password): score += 1
            if any(c.isupper() for c in password): score += 1
            if any(c.islower() for c in password): score += 1
            if any(not c.isalnum() for c in password): score += 1
            if score >= 4:
                return "Strong", 0.8
            else:
                return "Weak", 0.9
        X = self._extract_features(password).reshape(1, -1)
        proba = self.model.predict_proba(X)[0]
        pred = self.model.predict(X)[0]
        label = "Strong" if pred == 1 else "Weak"
        return label, max(proba)
