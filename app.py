import os
import cv2
import ssl
import json
import base64
import sqlite3
import urllib.request
import numpy as np
from datetime import datetime, date
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

app = FastAPI(title="AI Face Recognition Attendance System")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.getenv("DB_PATH", os.path.join(BASE_DIR, "attendance.db"))
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")


def ensure_models():
    ssl_ctx = ssl._create_unverified_context()
    for url, path in [(YUNET_URL, YUNET_PATH), (SFACE_URL, SFACE_PATH)]:
        if not os.path.exists(path):
            try:
                print(f"Downloading {os.path.basename(path)}...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, context=ssl_ctx, timeout=60) as resp, open(path, "wb") as out:
                    out.write(resp.read())
            except Exception as e:
                print(f"Model download warning ({os.path.basename(path)}): {e}")


ensure_models()


def get_db():
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            emp_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            embedding TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            emp_id TEXT NOT NULL,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            confidence REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id),
            UNIQUE(user_id, date)
        )
    """)
    conn.commit()
    conn.close()


init_db()


def decode_base64_image(image_b64: str) -> np.ndarray:
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]
    img_bytes = base64.b64decode(image_b64)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image data")
    return img


def extract_face_embedding(img: np.ndarray) -> np.ndarray:
    if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
        ensure_models()
    if not os.path.exists(YUNET_PATH) or not os.path.exists(SFACE_PATH):
        raise HTTPException(status_code=500, detail="Face recognition models not available on server.")

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced_img = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

    h, w, _ = enhanced_img.shape
    detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (w, h), 0.50, 0.3, 5000)
    _, faces = detector.detect(enhanced_img)

    if faces is None or len(faces) == 0:
        raise HTTPException(status_code=400, detail="No face detected. Ensure good lighting and face the camera.")
    if len(faces) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces detected. Only one person should be in frame.")

    recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
    aligned_face = recognizer.alignCrop(enhanced_img, faces[0])
    feature = recognizer.feature(aligned_face)
    return feature.flatten()


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(emb1, emb2) / (norm1 * norm2))


class RegisterRequest(BaseModel):
    emp_id: str
    name: str
    department: str
    image: str


class AttendanceRequest(BaseModel):
    image: str


@app.get("/")
def serve_frontend():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=500, detail="static/index.html not found on server.")
    return FileResponse(index_path)


@app.post("/api/register")
def register_user(req: RegisterRequest):
    if not req.emp_id.strip() or not req.name.strip():
        raise HTTPException(status_code=400, detail="Employee/Student ID and Name are required.")

    img = decode_base64_image(req.image)
    embedding = extract_face_embedding(img)
    embedding_json = json.dumps(embedding.tolist())

    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (emp_id, name, department, embedding, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                req.emp_id.strip(),
                req.name.strip(),
                req.department.strip() or "General",
                embedding_json,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=400, detail=f"ID '{req.emp_id}' is already registered.")
    conn.close()

    return {"status": "success", "message": f"{req.name} registered successfully!"}


@app.post("/api/mark-attendance")
def mark_attendance(req: AttendanceRequest):
    img = decode_base64_image(req.image)
    live_embedding = extract_face_embedding(img)

    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users")
    users = cursor.fetchall()

    if not users:
        conn.close()
        raise HTTPException(status_code=404, detail="No registered users found in database.")

    best_match = None
    best_score = -1.0
    THRESHOLD = 0.42

    for user in users:
        stored_emb = np.array(json.loads(user["embedding"]), dtype=np.float32)
        score = cosine_similarity(live_embedding, stored_emb)
        if score > best_score:
            best_score = score
            best_match = user

    if best_score < THRESHOLD or best_match is None:
        conn.close()
        raise HTTPException(
            status_code=401,
            detail=f"Face not recognized (Match score: {round(best_score * 100, 1)}%). Please register first.",
        )

    today_str = date.today().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")
    confidence_pct = round(min(best_score * 100, 99.9), 2)

    cursor.execute(
        "SELECT * FROM attendance WHERE user_id = ? AND date = ?",
        (best_match["id"], today_str),
    )
    existing = cursor.fetchone()

    if existing:
        conn.close()
        return {
            "status": "already_marked",
            "message": f"Attendance already marked today for {best_match['name']} at {existing['time']}.",
            "user": {
                "emp_id": best_match["emp_id"],
                "name": best_match["name"],
                "department": best_match["department"],
                "time": existing["time"],
                "confidence": existing["confidence"],
            },
        }

    cursor.execute(
        """
        INSERT INTO attendance (user_id, emp_id, name, department, date, time, confidence, status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            best_match["id"],
            best_match["emp_id"],
            best_match["name"],
            best_match["department"],
            today_str,
            now_time,
            confidence_pct,
            "Present",
        ),
    )
    conn.commit()
    conn.close()

    return {
        "status": "marked",
        "message": f"Welcome, {best_match['name']}! Attendance marked.",
        "user": {
            "emp_id": best_match["emp_id"],
            "name": best_match["name"],
            "department": best_match["department"],
            "time": now_time,
            "confidence": confidence_pct,
        },
    }


@app.get("/api/dashboard")
def get_dashboard():
    conn = get_db()
    cursor = conn.cursor()
    today_str = date.today().strftime("%Y-%m-%d")

    cursor.execute("SELECT id, emp_id, name, department, created_at FROM users ORDER BY id DESC")
    users = [dict(row) for row in cursor.fetchall()]

    cursor.execute("SELECT * FROM attendance ORDER BY id DESC LIMIT 100")
    logs = [dict(row) for row in cursor.fetchall()]

    cursor.execute("SELECT COUNT(*) as cnt FROM attendance WHERE date = ?", (today_str,))
    present_today = cursor.fetchone()["cnt"]

    conn.close()
    return {
        "total_users": len(users),
        "present_today": present_today,
        "users": users,
        "logs": logs,
    }


@app.delete("/api/users/{emp_id}")
def delete_user(emp_id: str):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM attendance WHERE emp_id = ?", (emp_id,))
    cursor.execute("DELETE FROM users WHERE emp_id = ?", (emp_id,))
    conn.commit()
    cursor.close()
    return {"status": "deleted"}


@app.get("/api/export-csv")
def export_csv():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT emp_id, name, department, date, time, confidence, status FROM attendance ORDER BY date DESC, time DESC")
    rows = cursor.fetchall()
    conn.close()

    csv_lines = ["ID,Name,Department,Date,Time,Confidence(%),Status"]
    for r in rows:
        csv_lines.append(f"{r['emp_id']},{r['name']},{r['department']},{r['date']},{r['time']},{r['confidence']},{r['status']}")

    return Response(
        content="\n".join(csv_lines),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=attendance_report.csv"},
    )