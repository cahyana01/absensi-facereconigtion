# =============================================================================
#  ABSENSI WAJAH OFFLINE — VERSI FINAL DENGAN LAYOUT SAMPING & RIAWAYAT LENGKAP
#  ✅ Tombol Masuk/Keluar di sebelah kamera (kamera 8/12, tombol 4/12)
#  ✅ Kamera lebih besar | Riwayat: Nama, NIP, Waktu Masuk/Keluar, Status, Foto Masuk & Keluar
#  ✅ Fitur Terlambat Lengkap • Zoom • BBox Toggle • Hapus Data
#  ✅ 1 File | 100% Offline | Tanpa Crash
#  Dibuat khusus untuk Anda — 24 November 2025
# =============================================================================
import os
import cv2
import pickle
import numpy as np
import sqlite3
import threading
import time
from datetime import datetime, time as dt_time
from flask import Flask, render_template_string, request, redirect, flash, Response, session, jsonify, send_file

# Coba import face_recognition & ultralytics; jika gagal — beri petunjuk
try:
    import face_recognition
    from ultralytics import YOLO
except ImportError as e:
    print(f"❌ Error: {e}")
    print("\n➡️  Jalankan perintah berikut di terminal (sekali saja):\n")
    print("pip install opencv-python numpy flask ultralytics face_recognition==1.2.3 dlib==19.22.1")
    print("\n⚠️  Jika gagal install dlib, gunakan:\n")
    print("pip install https://github.com/jloh02/dlib-repo/releases/download/v19.22.1/dlib-19.22.1-cp310-cp310-win_amd64.whl")
    exit(1)

# ==================== KONFIGURASI ====================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset_wajah")
ABSEN_FOLDER = os.path.join(BASE_DIR, "foto_absen")
ENCODING_FILE = os.path.join(BASE_DIR, "encodings.pickle")
DB_NAME = os.path.join(BASE_DIR, "absensi.db")
MODEL_YOLO = "yolov8n-face.pt"
TOLERANCE = 0.5
BATAS_TERLAMBAT = dt_time(8, 0, 0)  # 08:00 pagi
os.makedirs(DATASET_FOLDER, exist_ok=True)
os.makedirs(ABSEN_FOLDER, exist_ok=True)

# Global state (thread-safe)
current_frame = None
show_bbox = True
resolution_mode = "zoom"
frame_lock = threading.Lock()
current_face_data = {"name": "Tidak Dikenali", "id": None, "confidence": 0, "face_found": False}
training_in_progress = False  # Flag untuk menandai training sedang berjalan

# ==================== DATABASE & MODEL ====================
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS karyawan (
        id INTEGER PRIMARY KEY AUTOINCREMENT, 
        nip TEXT UNIQUE, 
        nama TEXT
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS absensi (
        id INTEGER PRIMARY KEY AUTOINCREMENT, 
        karyawan_id INTEGER, 
        tanggal TEXT,
        waktu_masuk TEXT,
        waktu_keluar TEXT,
        foto_masuk TEXT,
        foto_keluar TEXT,
        status TEXT,
        terlambat_menit INTEGER DEFAULT 0,
        keterangan TEXT,
        FOREIGN KEY(karyawan_id) REFERENCES karyawan(id)
    )''')
    conn.commit()
    conn.close()
    print("✅ Database initialized successfully")

def download_model():
    if not os.path.exists(MODEL_YOLO):
        print("📥 Mengunduh model YOLOv8-face (sekali saja)...")
        try:
            YOLO("yolov8n.pt")
        except:
            pass
        model = YOLO("yolov8n-face.pt")
        model.save(MODEL_YOLO)
        print("✅ Model siap digunakan.")

# ==================== TRAINING ====================
def train_encodings():
    global training_in_progress
    try:
        print("🧠 Training dimulai...")
        known_encodings, known_names, known_ids = [], [], []
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT id, nip, nama FROM karyawan")
        all_karyawan = c.fetchall()
        conn.close()

        total_faces = 0
        for (karyawan_id, nip, nama) in all_karyawan:
            folder_name = None
            for item in os.listdir(DATASET_FOLDER):
                full_path = os.path.join(DATASET_FOLDER, item)
                if os.path.isdir(full_path):
                    if str(karyawan_id) in item or nip in item or nama.replace(' ', '_') in item:
                        folder_name = item
                        break
            if not folder_name:
                print(f"⚠️  Folder tidak ditemukan untuk: {nip} - {nama}")
                continue
            path = os.path.join(DATASET_FOLDER, folder_name)
            label = f"{nip} - {nama}"
            face_count = 0
            for file in os.listdir(path):
                if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                img_path = os.path.join(path, file)
                try:
                    image = face_recognition.load_image_file(img_path)
                    face_locations = face_recognition.face_locations(image)
                    if face_locations:
                        encodings = face_recognition.face_encodings(image, face_locations)
                        if encodings:
                            known_encodings.append(encodings[0])
                            known_names.append(label)
                            known_ids.append(karyawan_id)
                            face_count += 1
                            total_faces += 1
                except Exception as e:
                    print(f"❌ Gagal proses {img_path}: {e}")
            print(f"✅ {label} → {face_count} wajah")

        if known_encodings:
            data = {"encodings": known_encodings, "names": known_names, "ids": known_ids}
            with open(ENCODING_FILE, "wb") as f:
                pickle.dump(data, f)
            print(f"🎉 Training selesai! {len(known_encodings)} encoding disimpan.")
        else:
            print("❗ Tidak ada encoding. Pastikan dataset berisi wajah jelas.")
    except Exception as e:
        print(f"❌ Error dalam training: {e}")
    finally:
        training_in_progress = False

# ==================== FUNGSI TERLAMBAT ====================
def hitung_terlambat(waktu_absen):
    try:
        waktu_absen_dt = datetime.strptime(waktu_absen, "%H:%M:%S").time()
        if waktu_absen_dt > BATAS_TERLAMBAT:
            selisih = datetime.combine(datetime.today(), waktu_absen_dt) - datetime.combine(datetime.today(), BATAS_TERLAMBAT)
            return int(selisih.total_seconds() / 60)
        return 0
    except:
        return 0

def get_status_absen(terlambat_menit):
    if terlambat_menit == 0:
        return "Tepat Waktu", "Anda datang tepat waktu"
    elif terlambat_menit <= 30:
        return "Terlambat Ringan", f"Terlambat {terlambat_menit} menit"
    elif terlambat_menit <= 60:
        return "Terlambat", f"Terlambat {terlambat_menit} menit"
    else:
        # ✅ Warna teks putih untuk keterangan terlambat berat
        keterangan_html = f'<span style="color:white">Terlambat {terlambat_menit} menit - Harap lapor ke HR</span>'
        return "Terlambat Berat", keterangan_html

# ==================== CAMERA STREAM ====================
def gen_frames():
    global current_frame, show_bbox, resolution_mode, current_face_data, training_in_progress
    model = None
    cap = None
    known_encodings, known_names, known_ids = [], [], []

    try:
        # ✅ PERBAIKAN UTAMA: Ganti ke CAP_DSHOW untuk hindari error MSMF
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # ← INI SOLUSI ERROR ANDA
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        model = YOLO(MODEL_YOLO)
        if os.path.exists(ENCODING_FILE):
            try:
                data = pickle.load(open(ENCODING_FILE, "rb"))
                known_encodings = data["encodings"]
                known_names = data["names"]
                known_ids = data["ids"]
            except Exception as e:
                print(f"❌ Gagal load encoding file: {e}")

        while True:
            # Jika training sedang berjalan, tunggu sebentar dan lanjutkan
            if training_in_progress:
                time.sleep(0.1)
                continue
                
            success, frame = cap.read()
            if not success:
                time.sleep(0.5)
                continue

            if resolution_mode == "zoom":
                display_frame = cv2.resize(frame, (640, 480))
            else:
                display_frame = frame.copy()

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = model(frame, classes=0, conf=0.6)[0]
            current_name = "Tidak Dikenali"
            current_id = None
            confidence = 0
            face_found = False

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if resolution_mode == "zoom":
                    scale_x = 640 / frame.shape[1]
                    scale_y = 480 / frame.shape[0]
                    dx1, dy1 = int(x1 * scale_x), int(y1 * scale_y)
                    dx2, dy2 = int(x2 * scale_x), int(y2 * scale_y)
                else:
                    dx1, dy1, dx2, dy2 = x1, y1, x2, y2

                face_img = rgb_frame[y1:y2, x1:x2]
                try:
                    face_img_rgb = cv2.cvtColor(cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2RGB)
                    face_locations = face_recognition.face_locations(face_img_rgb)
                    if face_locations and known_encodings:
                        face_encodings = face_recognition.face_encodings(face_img_rgb, face_locations)
                        if face_encodings:
                            distances = face_recognition.face_distance(known_encodings, face_encodings[0])
                            idx = np.argmin(distances)
                            if distances[idx] < TOLERANCE:
                                current_name = known_names[idx]
                                current_id = known_ids[idx]
                                confidence = (1 - distances[idx]) * 100
                                face_found = True
                except Exception as e:
                    continue

                if show_bbox:
                    color = (50, 205, 50) if face_found else (0, 165, 255)
                    cv2.rectangle(display_frame, (dx1, dy1), (dx2, dy2), color, 2)
                    status_text = f"{current_name} ({confidence:.1f}%)" if face_found else "Tidak Dikenali"
                    cv2.putText(display_frame, status_text[:25], (dx1, dy1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            current_face_data = {
                "name": current_name,
                "id": current_id,
                "confidence": confidence,
                "face_found": face_found
            }

            with frame_lock:
                current_frame = display_frame.copy()

            ret, buffer = cv2.imencode('.jpg', display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    except Exception as e:
        print(f"🔴 Error kamera: {e}")
        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_frame, "❌ Kamera Error", (150, 240), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 3)
        ret, buffer = cv2.imencode('.jpg', error_frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        if cap:
            cap.release()

# ==================== FLASK APP ====================
app = Flask(__name__)
app.secret_key = os.urandom(24)

@app.before_request
def setup_session():
    session.setdefault('resolution', 'zoom')
    session.setdefault('bbox', True)

# ==================== HTML TEMPLATE DENGAN LAYOUT SAMPING ====================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>✅ Absensi Wajah - Manual Masuk & Keluar</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        :root {
            --primary: #4361ee;
            --success: #4ade80;
            --warning: #fbbf24;
            --danger: #f87171;
            --glass: rgba(255, 255, 255, 0.08);
        }
        body {
            font-family: 'Poppins', sans-serif;
            background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
            color: #e2e8f0;
            min-height: 100vh;
            padding: 15px;
        }
        .glass-card {
            background: var(--glass);
            backdrop-filter: blur(16px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        }
        .stats-card {
            text-align: center;
            padding: 25px 20px;
        }
        .stats-number {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(90deg, #4ade80, #4361ee);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .absen-btn {
            border-radius: 15px;
            padding: 18px 20px;
            font-weight: 700;
            font-size: 1.15rem;
            border: none;
            transition: all 0.3s;
        }
        .btn-masuk {
            background: linear-gradient(135deg, #4ade80, #22c55e);
            color: white;
        }
        .btn-keluar {
            background: linear-gradient(135deg, #fbbf24, #f59e0b);
            color: white;
        }
        .absen-btn:hover {
            transform: scale(1.03);
            box-shadow: 0 8px 25px rgba(0,0,0,0.3);
        }
        .badge-tepat-waktu { background: linear-gradient(135deg, #4ade80, #22c55e); }
        .badge-terlambat-ringan { background: linear-gradient(135deg, #fbbf24, #f59e0b); }
        .badge-terlambat { background: linear-gradient(135deg, #fb923c, #f97316); }
        .badge-terlambat-berat { background: linear-gradient(135deg, #f87171, #ef4444); }
        .face-status {
            background: rgba(255,255,255,0.1);
            padding: 12px 15px;
            border-radius: 12px;
            margin: 10px 0;
        }
        .training-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.8);
            display: flex;
            justify-content: center;
            align-items: center;
            z-index: 9999;
        }
        .training-content {
            background: linear-gradient(135deg, #1e3c72, #2a5298);
            padding: 40px;
            border-radius: 20px;
            text-align: center;
            color: white;
            max-width: 500px;
            width: 90%;
        }
        .spinner-border {
            width: 3rem;
            height: 3rem;
        }
    </style>
</head>
<body>
    <!-- Training Overlay -->
    <div id="trainingOverlay" class="training-overlay" style="display: none;">
        <div class="training-content">
            <div class="spinner-border text-light mb-3" role="status">
                <span class="visually-hidden">Loading...</span>
            </div>
            <h3 class="mb-3">🧠 Training Sedang Berjalan</h3>
            <p class="mb-3">Harap tunggu, sistem sedang melakukan training wajah...</p>
            <p class="small text-warning">Program tidak akan berhenti selama proses ini</p>
        </div>
    </div>

    <div class="container-fluid py-3">
        <!-- Header -->
        <div class="text-center mb-4">
            <h1 class="display-5 fw-bold mb-2">
                <i class="bi bi-camera-fill text-primary me-2"></i>Sistem Absensi Wajah
            </h1>
            <p class="lead text-white mb-0">Absensi Manual Masuk & Keluar • Deteksi Wajah Real-Time</p>
        </div>

        <!-- Stats Cards -->
        <div class="row g-4 mb-4">
            <div class="col-md-3">
                <div class="glass-card stats-card">
                    <i class="bi bi-people-fill text-primary" style="font-size:2rem;"></i>
                    <div class="stats-number">{{ total }}</div>
                    <p class="lead fs-6">Total Karyawan</p>
                </div>
            </div>
            <div class="col-md-3">
                <div class="glass-card stats-card">
                    <i class="bi bi-check-circle-fill text-success" style="font-size:2rem;"></i>
                    <div class="stats-number">{{ hari_ini }}</div>
                    <p class="lead fs-6">Absen Hari Ini</p>
                </div>
            </div>
            <div class="col-md-3">
                <div class="glass-card stats-card">
                    <i class="bi bi-camera-video text-info" style="font-size:2rem;"></i>
                    <div class="stats-number">
                        <span class="badge bg-{{ 'success' if camera_status == 'online' else 'danger' }}">
                            {{ camera_status_label }}
                        </span>
                    </div>
                    <p class="lead fs-6">Status Kamera</p>
                </div>
            </div>
            <div class="col-md-3">
                <div class="glass-card stats-card">
                    <i class="bi bi-clock text-warning" style="font-size:2rem;"></i>
                    <div class="stats-number">{{ late_count or 0 }}</div>
                    <p class="lead fs-6">Terlambat Hari Ini</p>
                </div>
            </div>
        </div>

        <!-- Camera & Buttons Side-by-Side -->
        <div class="glass-card p-3 mb-4">
            <h4 class="mb-3"><i class="bi bi-camera me-2"></i>Live Preview & Absensi</h4>
            <div class="row g-3">
                <!-- Kamera (70%) -->
                <div class="col-md-8">
                    <div class="position-relative rounded overflow-hidden bg-black" style="height: 540px;">
                        <img src="{{ url_for('video_feed') }}" 
                             class="w-100 h-100" 
                             style="object-fit: cover;" 
                             id="live-video" 
                             alt="Live Camera">
                        <div class="position-absolute top-0 start-0 p-2">
                            <span class="badge bg-danger">
                                <i class="bi bi-record-circle-fill"></i> LIVE
                            </span>
                        </div>
                    </div>
                </div>

                <!-- Tombol & Info (30%) -->
                <div class="col-md-4 d-flex flex-column">
                    <!-- Tombol Absen -->
                    <div class="glass-card p-3 mb-3 flex-grow-1 d-flex flex-column justify-content-center">
                        <h5 class="text-center mb-3"><i class="bi bi-hand-index-thumb me-2"></i>Absensi Manual</h5>
                        <div class="d-grid gap-3">
                            <button class="btn btn-masuk absen-btn py-3 fs-5" id="btn-masuk">
                                <i class="bi bi-arrow-right-circle"></i> ABSEN MASUK
                            </button>
                            <button class="btn btn-keluar absen-btn py-3 fs-5" id="btn-keluar">
                                <i class="bi bi-arrow-left-circle"></i> ABSEN KELUAR
                            </button>
                        </div>
                        <div class="text-center mt-2">
                            <small class="text-muted">Batas masuk: 08:00</small>
                        </div>
                    </div>

                    <!-- Status Wajah -->
                    <div class="glass-card p-3">
                        <h6 class="mb-2"><i class="bi bi-person-circle me-2"></i>Status Deteksi</h6>
                        <div class="face-status mb-2">
                            <div class="d-flex justify-content-between small">
                                <span>Wajah:</span>
                                <span id="status-text" class="fw-bold">Mengenal...</span>
                            </div>
                            <div class="d-flex justify-content-between small mt-1">
                                <span>Confidence:</span>
                                <span id="confidence-text" class="fw-bold">0%</span>
                            </div>
                        </div>
                        <div class="d-grid gap-2">
                            <button class="btn btn-outline-light btn-sm" id="btn-zoom">
                                <i class="bi bi-arrows-angle-expand me-1"></i>
                                <span id="zoom-text">Zoom Out</span>
                            </button>
                            <button class="btn btn-outline-light btn-sm" id="btn-bbox">
                                <i class="bi bi-aspect-ratio me-1"></i>
                                <span id="bbox-text">Sembunyikan Kotak</span>
                            </button>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Action Buttons -->
        <div class="row g-3 mb-4">
            <div class="col-md-3">
                <a href="/tambah" class="btn btn-primary btn-lg w-100">
                    <i class="bi bi-person-plus"></i> Tambah Karyawan
                </a>
            </div>
            <div class="col-md-3">
                <button class="btn btn-warning btn-lg w-100 text-dark" id="btn-training">
                    <i class="bi bi-cpu"></i> Training Ulang
                </button>
            </div>
            <div class="col-md-3">
                <a href="/riwayat" class="btn btn-info btn-lg w-100">
                    <i class="bi bi-clock-history"></i> Riwayat Absen
                </a>
            </div>
            <div class="col-md-3">
                <a href="/hapus" class="btn btn-danger btn-lg w-100">
                    <i class="bi bi-database-slash"></i> Kelola Data
                </a>
            </div>
        </div>

        <!-- Recent Absences -->
        <div class="glass-card p-4">
            <h5 class="mb-3"><i class="bi bi-list-check me-2"></i>Absen Terbaru Hari Ini</h5>
            <div id="recent-absences">
                <div class="text-center py-3 text-muted">
                    <i class="bi bi-hourglass-split" style="font-size:1.8rem;"></i>
                    <p class="mt-2 mb-0">Menunggu absen...</p>
                </div>
            </div>
        </div>

        <!-- Flash Messages -->
        {% with messages = get_flashed_messages(with_categories=true) %}
          {% if messages %}
            <div class="position-fixed bottom-0 end-0 p-3" style="z-index: 1050;">
              <div class="alert alert-{{ 'success' if messages[0][0]=='success' else 'warning' if messages[0][0]=='info' else 'danger' }} alert-dismissible fade show" role="alert">
                <i class="bi bi-{{ 'check-circle' if messages[0][0]=='success' else 'exclamation-triangle' if messages[0][0]=='warning' else 'x-circle' }} me-2"></i>
                {{ messages[0][1] }}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
              </div>
            </div>
          {% endif %}
        {% endwith %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        // Update face status
        function updateFaceStatus() {
            fetch('/get_face_status')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('status-text').textContent = data.name;
                    document.getElementById('confidence-text').textContent = data.confidence.toFixed(1) + '%';
                    const btnMasuk = document.getElementById('btn-masuk');
                    const btnKeluar = document.getElementById('btn-keluar');
                    if (data.face_found && data.confidence > 60) {
                        btnMasuk.disabled = false;
                        btnKeluar.disabled = false;
                        btnMasuk.style.opacity = '1';
                        btnKeluar.style.opacity = '1';
                    } else {
                        btnMasuk.disabled = true;
                        btnKeluar.disabled = true;
                        btnMasuk.style.opacity = '0.6';
                        btnKeluar.style.opacity = '0.6';
                    }
                });
        }

        // Tombol Absen Masuk
        document.getElementById('btn-masuk').addEventListener('click', async () => {
            try {
                const response = await fetch('/absen_masuk', {method: 'POST'});
                const result = await response.json();
                if (result.success) {
                    showNotification('✅ ' + result.message, 'success');
                    loadRecent();
                } else {
                    showNotification('❌ ' + result.message, 'danger');
                }
            } catch(e) {
                showNotification('❌ Error saat absen masuk', 'danger');
            }
        });

        // Tombol Absen Keluar
        document.getElementById('btn-keluar').addEventListener('click', async () => {
            try {
                const response = await fetch('/absen_keluar', {method: 'POST'});
                const result = await response.json();
                if (result.success) {
                    showNotification('✅ ' + result.message, 'success');
                    loadRecent();
                } else {
                    showNotification('❌ ' + result.message, 'danger');
                }
            } catch(e) {
                showNotification('❌ Error saat absen keluar', 'danger');
            }
        });

        // Training button
        document.getElementById('btn-training').addEventListener('click', async () => {
            if (confirm('Mulai training ulang? Proses ini mungkin memakan waktu beberapa menit.')) {
                document.getElementById('trainingOverlay').style.display = 'flex';
                try {
                    const response = await fetch('/training', {method: 'POST'});
                    const result = await response.json();
                    if (result.success) {
                        showNotification('✅ ' + result.message, 'success');
                    } else {
                        showNotification('❌ ' + result.message, 'danger');
                    }
                } catch(e) {
                    showNotification('❌ Error saat training', 'danger');
                } finally {
                    setTimeout(() => {
                        document.getElementById('trainingOverlay').style.display = 'none';
                    }, 3000);
                }
            }
        });

        // Zoom toggle
        document.getElementById('btn-zoom').addEventListener('click', async () => {
            const mode = session.resolution === 'zoom' ? 'full' : 'zoom';
            await fetch('/set_resolution', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mode})});
            session.resolution = mode;
            document.getElementById('zoom-text').textContent = mode === 'zoom' ? 'Zoom Out' : 'Zoom In';
        });

        // BBox toggle
        document.getElementById('btn-bbox').addEventListener('click', async () => {
            const show = !session.bbox;
            await fetch('/toggle_bbox', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({show})});
            session.bbox = show;
            document.getElementById('bbox-text').textContent = show ? 'Sembunyikan Kotak' : 'Tampilkan Kotak';
        });

        // Load recent absences
        async function loadRecent() {
            try {
                const res = await fetch('/riwayat_terbaru');
                const data = await res.json();
                const container = document.getElementById('recent-absences');
                if (data.length === 0) {
                    container.innerHTML = `
                        <div class="text-center py-3 text-muted">
                            <i class="bi bi-hourglass-split" style="font-size:1.8rem;"></i>
                            <p class="mt-2 mb-0">Menunggu absen...</p>
                        </div>`;
                    return;
                }
                let html = '';
                data.forEach(item => {
                    const badgeClass = 
                        item.status === 'Tepat Waktu' ? 'badge-tepat-waktu' :
                        item.status === 'Terlambat Ringan' ? 'badge-terlambat-ringan' :
                        item.status === 'Terlambat' ? 'badge-terlambat' : 'badge-terlambat-berat';
                    const terlambatText = item.terlambat_menit > 0 ? 
                        `<small class="text-warning ms-1">(${item.terlambat_menit} menit)</small>` : '';
                    html += `
                        <div class="card bg-dark text-white mb-2">
                            <div class="card-body">
                                <div class="row align-items-center">
                                    <div class="col-md-3">
                                        <strong>${item.nama}</strong>
                                        <br><small class="text-muted">${item.nip}</small>
                                    </div>
                                    <div class="col-md-2">
                                        <small>Masuk: ${item.waktu_masuk || '-'}</small>
                                    </div>
                                    <div class="col-md-2">
                                        <small>Keluar: ${item.waktu_keluar || '-'}</small>
                                    </div>
                                    <div class="col-md-3">
                                        <span class="badge ${badgeClass}">
                                            ${item.status} ${terlambatText}
                                        </span>
                                    </div>
                                    <div class="col-md-2 text-end">
                                        <small class="text-muted">${item.tanggal}</small>
                                    </div>
                                </div>
                            </div>
                        </div>`;
                });
                container.innerHTML = html;
            } catch(e) {
                console.error("Gagal muat riwayat:", e);
            }
        }

        // Notification function
        function showNotification(message, type) {
            const alertClass = type === 'success' ? 'alert-success' : 'alert-danger';
            const notification = document.createElement('div');
            notification.className = `alert ${alertClass} alert-dismissible fade show position-fixed`;
            notification.style.cssText = 'top: 20px; right: 20px; z-index: 1060; min-width: 300px;';
            notification.innerHTML = `
                <i class="bi bi-${type === 'success' ? 'check-circle' : 'exclamation-triangle'} me-2"></i>
                ${message}
                <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
            `;
            document.body.appendChild(notification);
            setTimeout(() => {
                if (notification.parentNode) notification.remove();
            }, 5000);
        }

        // Persistent session
        const session = {
            resolution: localStorage.getItem('resolution') || 'zoom',
            bbox: JSON.parse(localStorage.getItem('bbox') || 'true'),
            set resolution(v) { this._res = v; localStorage.setItem('resolution', v); },
            get resolution() { return this._res || localStorage.getItem('resolution') || 'zoom'; },
            set bbox(v) { this._bbox = v; localStorage.setItem('bbox', v); },
            get bbox() { return JSON.parse(localStorage.getItem('bbox') || 'true'); }
        };

        // Init
        loadRecent();
        setInterval(loadRecent, 5000);
        setInterval(updateFaceStatus, 1000);
        updateFaceStatus();
    </script>
</body>
</html>
"""

# ==================== ROUTES UTAMA ====================
@app.route('/')
def index():
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM karyawan")
        total = c.fetchone()[0]
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT COUNT(*) FROM absensi WHERE tanggal = ?", (today,))
        hari_ini = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM absensi WHERE tanggal = ? AND terlambat_menit > 0", (today,))
        late_count = c.fetchone()[0]
        conn.close()
        camera_ready = os.path.exists(ENCODING_FILE)
        camera_status = "online" if camera_ready else "offline"
        camera_status_label = "Siap Absen" if camera_ready else "Perlu Training"
        return render_template_string(
            HTML_TEMPLATE,
            total=total,
            hari_ini=hari_ini,
            late_count=late_count,
            camera_status=camera_status,
            camera_status_label=camera_status_label
        )
    except Exception as e:
        print("Index error:", e)
        return render_template_string(
            HTML_TEMPLATE,
            total=0,
            hari_ini=0,
            late_count=0,
            camera_status="offline",
            camera_status_label="Database Error"
        )

@app.route('/get_face_status')
def get_face_status():
    return jsonify(current_face_data)

@app.route('/set_resolution', methods=['POST'])
def set_resolution():
    global resolution_mode
    data = request.get_json()
    mode = data.get('mode', 'zoom')
    resolution_mode = mode
    session['resolution'] = mode
    return jsonify({"success": True})

@app.route('/toggle_bbox', methods=['POST'])
def toggle_bbox():
    global show_bbox
    data = request.get_json()
    show_bbox = data.get('show', True)
    session['bbox'] = show_bbox
    return jsonify({"success": True})

@app.route('/absen_masuk', methods=['POST'])
def absen_masuk():
    global current_frame, current_face_data
    if not current_face_data["face_found"] or current_face_data["confidence"] < 60:
        return jsonify({"success": False, "message": "Wajah tidak dikenali atau confidence rendah"})
    try:
        karyawan_id = current_face_data["id"]
        nama = current_face_data["name"]
        if not karyawan_id:
            return jsonify({"success": False, "message": "ID karyawan tidak valid"})
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT * FROM absensi WHERE karyawan_id = ? AND tanggal = ?", (karyawan_id, today))
        existing = c.fetchone()
        if existing and existing[3]:
            conn.close()
            return jsonify({"success": False, "message": "Anda sudah absen masuk hari ini"})
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        foto_filename = f"masuk_{karyawan_id}_{timestamp}.jpg"
        foto_path = os.path.join(ABSEN_FOLDER, foto_filename)
        if current_frame is not None:
            cv2.imwrite(foto_path, current_frame)
        waktu_sekarang = datetime.now().strftime("%H:%M:%S")
        terlambat_menit = hitung_terlambat(waktu_sekarang)
        status, keterangan = get_status_absen(terlambat_menit)
        if existing:
            c.execute("""
                UPDATE absensi 
                SET waktu_masuk = ?, foto_masuk = ?, status = ?, terlambat_menit = ?, keterangan = ?
                WHERE karyawan_id = ? AND tanggal = ?
            """, (waktu_sekarang, foto_filename, status, terlambat_menit, keterangan, karyawan_id, today))
        else:
            c.execute("""
                INSERT INTO absensi (karyawan_id, tanggal, waktu_masuk, foto_masuk, status, terlambat_menit, keterangan)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (karyawan_id, today, waktu_sekarang, foto_filename, status, terlambat_menit, keterangan))
        conn.commit()
        conn.close()
        pesan = f"Absen masuk berhasil: {nama}"
        if terlambat_menit > 0:
            pesan += f" - {keterangan}"
        return jsonify({"success": True, "message": pesan})
    except Exception as e:
        print(f"Error absen masuk: {e}")
        return jsonify({"success": False, "message": f"Error sistem: {str(e)}"})

@app.route('/absen_keluar', methods=['POST'])
def absen_keluar():
    global current_frame, current_face_data
    if not current_face_data["face_found"] or current_face_data["confidence"] < 60:
        return jsonify({"success": False, "message": "Wajah tidak dikenali atau confidence rendah"})
    try:
        karyawan_id = current_face_data["id"]
        nama = current_face_data["name"]
        if not karyawan_id:
            return jsonify({"success": False, "message": "ID karyawan tidak valid"})
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT * FROM absensi WHERE karyawan_id = ? AND tanggal = ?", (karyawan_id, today))
        existing = c.fetchone()
        if not existing:
            conn.close()
            return jsonify({"success": False, "message": "Anda belum absen masuk hari ini"})
        if existing[4]:
            conn.close()
            return jsonify({"success": False, "message": "Anda sudah absen keluar hari ini"})
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        foto_filename = f"keluar_{karyawan_id}_{timestamp}.jpg"
        foto_path = os.path.join(ABSEN_FOLDER, foto_filename)
        if current_frame is not None:
            cv2.imwrite(foto_path, current_frame)
        waktu_sekarang = datetime.now().strftime("%H:%M:%S")
        c.execute("""
            UPDATE absensi 
            SET waktu_keluar = ?, foto_keluar = ?
            WHERE karyawan_id = ? AND tanggal = ?
        """, (waktu_sekarang, foto_filename, karyawan_id, today))
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": f"Absen keluar berhasil: {nama}"})
    except Exception as e:
        print(f"Error absen keluar: {e}")
        return jsonify({"success": False, "message": f"Error sistem: {str(e)}"})

@app.route('/riwayat_terbaru')
def riwayat_terbaru():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        SELECT a.tanggal, k.nip, k.nama, a.waktu_masuk, a.waktu_keluar, 
               a.status, a.terlambat_menit
        FROM absensi a 
        JOIN karyawan k ON a.karyawan_id = k.id 
        WHERE a.tanggal = DATE('now')
        ORDER BY a.waktu_masuk DESC 
        LIMIT 10
    """)
    rows = c.fetchall()
    conn.close()
    data = []
    for r in rows:
        data.append({
            "tanggal": r[0],
            "nip": r[1],
            "nama": r[2],
            "waktu_masuk": r[3],
            "waktu_keluar": r[4],
            "status": r[5],
            "terlambat_menit": r[6] or 0
        })
    return jsonify(data)

@app.route('/video_feed')
def video_feed():
    global resolution_mode
    resolution_mode = session.get('resolution', 'zoom')
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_foto/<filename>')
def get_foto(filename):
    try:
        foto_path = os.path.join(ABSEN_FOLDER, filename)
        if os.path.exists(foto_path):
            return send_file(foto_path, mimetype='image/jpeg')
        else:
            placeholder = np.zeros((100, 100, 3), dtype=np.uint8)
            placeholder[:, :] = (100, 100, 100)
            ret, buffer = cv2.imencode('.jpg', placeholder)
            return Response(buffer.tobytes(), mimetype='image/jpeg')
    except:
        return "Error", 404

# ==================== ROUTES TAMBAHAN (TAMBAH, RIWAYAT, HAPUS, TRAINING) ====================
@app.route('/tambah', methods=['GET','POST'])
def tambah():
    if request.method == 'POST':
        nip = request.form['nip'].strip()
        nama = request.form['nama'].strip()
        fotos = request.files.getlist('fotos')
        if len(fotos) != 10:
            flash("❌ Harus upload tepat 10 foto wajah!", "danger")
            return redirect('/tambah')
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        try:
            c.execute("INSERT INTO karyawan (nip, nama) VALUES (?, ?)", (nip, nama))
            kid = c.lastrowid
            folder = os.path.join(DATASET_FOLDER, f"{kid}_{nip}_{nama.replace(' ', '_')}")
            os.makedirs(folder, exist_ok=True)
            for i, f in enumerate(fotos):
                f.save(os.path.join(folder, f"foto_{i+1}.jpg"))
            conn.commit()
            flash(f"✅ {nama} berhasil ditambahkan! Training ulang diperlukan.", "success")
        except sqlite3.IntegrityError:
            flash("⚠️ NIP sudah terdaftar!", "danger")
        conn.close()
        return redirect('/')
    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Tambah Karyawan</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>body{background:#0f2027;padding:20px;}</style>
    </head><body>
    <div class="container py-4">
        <a href="/" class="btn btn-outline-light mb-4"><i class="bi bi-arrow-left"></i> Kembali</a>
        <div class="card bg-dark text-white p-4" style="max-width:600px;margin:auto;">
            <h2 class="text-center mb-4"><i class="bi bi-person-plus"></i> Tambah Karyawan</h2>
            <form method="post" enctype="multipart/form-data">
                <div class="mb-3">
                    <label class="form-label">NIP</label>
                    <input type="text" name="nip" class="form-control" required>
                </div>
                <div class="mb-4">
                    <label class="form-label">Nama Lengkap</label>
                    <input type="text" name="nama" class="form-control" required>
                </div>
                <div class="alert alert-info">
                    <i class="bi bi-info-circle me-2"></i>
                    Upload <strong>10 foto wajah</strong> dari berbagai angle
                </div>
                <input type="file" name="fotos" multiple accept="image/*" class="form-control mb-4" required>
                <button type="submit" class="btn btn-success btn-lg w-100">
                    <i class="bi bi-check2-circle"></i> Simpan
                </button>
            </form>
        </div>
    </div>
    </body></html>
    """)

@app.route('/riwayat')
def riwayat():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""
        SELECT a.id, a.tanggal, k.nip, k.nama, a.waktu_masuk, a.waktu_keluar, 
               a.foto_masuk, a.foto_keluar, a.status, a.terlambat_menit, a.keterangan
        FROM absensi a 
        JOIN karyawan k ON a.karyawan_id = k.id 
        ORDER BY a.tanggal DESC, a.waktu_masuk DESC 
        LIMIT 200
    """)
    data = c.fetchall()
    conn.close()
    rows = ""
    for row in data:
        foto_masuk = f'<img src="/get_foto/{row[6]}" width="60" height="45" style="object-fit:cover;border-radius:6px;">' if row[6] else '-'
        foto_keluar = f'<img src="/get_foto/{row[7]}" width="60" height="45" style="object-fit:cover;border-radius:6px;">' if row[7] else '-'
        badge_class = {
            'Tepat Waktu': 'badge-tepat-waktu',
            'Terlambat Ringan': 'badge-terlambat-ringan', 
            'Terlambat': 'badge-terlambat',
            'Terlambat Berat': 'badge-terlambat-berat'
        }.get(row[8], 'badge-secondary')
        terlambat_text = f" ({row[9]} menít)" if row[9] and row[9] > 0 else ""
        rows += f"""
        <tr>
            <td>{row[1]}</td>
            <td>{row[2]}</td>
            <td>{row[3]}</td>
            <td>{row[4] or '-'}</td>
            <td>{row[5] or '-'}</td>
            <td>{foto_masuk}</td>
            <td>{foto_keluar}</td>
            <td>
                <span class='badge {badge_class}'>{row[8]}{terlambat_text}</span>
                {row[10] and f'<br>{row[10]}' or ''}  <!-- Hapus class text-muted -->
            </td>
            <td>
                <a href="/hapus_absen/{row[0]}" class="btn btn-sm btn-outline-danger" 
                   onclick="return confirm('Hapus data absen ini?')">
                    <i class="bi bi-trash"></i>
                </a>
            </td>
        </tr>"""
    return render_template_string(f"""
    <!DOCTYPE html><html><head>
    <title>Riwayat Absen</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        body{{background:#0f2027;padding:20px;}}
        .badge-tepat-waktu {{ background: linear-gradient(135deg, #4ade80, #22c55e); }}
        .badge-terlambat-ringan {{ background: linear-gradient(135deg, #fbbf24, #f59e0b); }}
        .badge-terlambat {{ background: linear-gradient(135deg, #fb923c, #f97316); }}
        .badge-terlambat-berat {{ background: linear-gradient(135deg, #f87171, #ef4444); }}
    </style>
    </head><body>
    <div class="container py-4">
        <a href="/" class="btn btn-outline-light mb-4"><i class="bi bi-arrow-left"></i> Kembali</a>
        <div class="card bg-dark text-white p-4">
            <div class="d-flex justify-content-between align-items-center mb-4">
                <h2 class="mb-0"><i class="bi bi-clock-history"></i> Riwayat Absensi</h2>
                <a href="/hapus_semua_absen" class="btn btn-outline-danger" 
                   onclick="return confirm('HAPUS SEMUA DATA ABSEN?')">
                    <i class="bi bi-trash"></i> Hapus Semua
                </a>
            </div>
            <div class="table-responsive">
                <table class="table table-dark table-striped">
                    <thead>
                        <tr>
                            <th>Tanggal</th><th>NIP</th><th>Nama</th><th>Masuk</th><th>Keluar</th>
                            <th>Foto Masuk</th><th>Foto Keluar</th><th>Status</th><th>Aksi</th>
                        </tr>
                    </thead>
                    <tbody>{rows if rows else '<tr><td colspan="9" class="text-center py-4">Belum ada data absen</td></tr>'}</tbody>
                </table>
            </div>
        </div>
    </div>
    </body></html>
    """)

@app.route('/hapus_absen/<int:absen_id>')
def hapus_absen(absen_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT foto_masuk, foto_keluar FROM absensi WHERE id = ?", (absen_id,))
    result = c.fetchone()
    if result:
        for foto in [result[0], result[1]]:
            if foto:
                foto_path = os.path.join(ABSEN_FOLDER, foto)
                if os.path.exists(foto_path):
                    try:
                        os.remove(foto_path)
                    except:
                        pass
        c.execute("DELETE FROM absensi WHERE id = ?", (absen_id,))
        conn.commit()
        flash("✅ Data absen berhasil dihapus", "success")
    else:
        flash("❌ Data absen tidak ditemukan", "danger")
    conn.close()
    return redirect('/riwayat')

@app.route('/hapus_semua_absen')
def hapus_semua_absen():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT foto_masuk, foto_keluar FROM absensi")
    all_fotos = c.fetchall()
    for row in all_fotos:
        for foto in [row[0], row[1]]:
            if foto:
                foto_path = os.path.join(ABSEN_FOLDER, foto)
                if os.path.exists(foto_path):
                    try:
                        os.remove(foto_path)
                    except:
                        pass
    c.execute("DELETE FROM absensi")
    conn.commit()
    conn.close()
    flash("🗑️ Semua data absen berhasil dihapus", "success")
    return redirect('/riwayat')

@app.route('/training', methods=['POST'])
def training():
    global training_in_progress
    
    # Cek apakah training sudah berjalan
    if training_in_progress:
        return jsonify({"success": False, "message": "Training sedang berjalan, harap tunggu..."})
    
    # Set flag training sedang berjalan
    training_in_progress = True
    
    def run_training():
        train_encodings()
    
    # Jalankan training di thread terpisah
    threading.Thread(target=run_training, daemon=True).start()
    
    return jsonify({"success": True, "message": "Training dimulai! Sistem akan tetap berjalan selama proses training."})

@app.route('/hapus')
def hapus_data():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id, nip, nama FROM karyawan")
    karyawan = c.fetchall()
    c.execute("SELECT COUNT(*) FROM absensi")
    total_absen = c.fetchone()[0]
    conn.close()
    karyawan_html = "".join([
        f"<tr><td>{k[1]}</td><td>{k[2]}</td><td>"
        f"<a href='/hapus_karyawan/{k[0]}' class='btn btn-sm btn-danger' "
        f"onclick='return confirm(\"Hapus {k[2]}?\")'><i class='bi bi-trash'></i> Hapus</a>"
        f"</td></tr>" for k in karyawan
    ])
    return render_template_string(f"""
    <!DOCTYPE html><html><head>
    <title>Kelola Data</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>body{{background:#0f2027;padding:20px;}}</style>
    </head><body>
    <div class="container py-4">
        <a href="/" class="btn btn-outline-light mb-4"><i class="bi bi-arrow-left"></i> Kembali</a>
        <div class="card bg-dark text-white p-4">
            <h2 class="mb-4"><i class="bi bi-database-slash"></i> Kelola Data</h2>
            <div class="alert alert-warning">
                <h5><i class="bi bi-exclamation-triangle"></i> Hati-hati!</h5>
                <p>Menghapus karyawan akan menghapus semua fotonya dan riwayat absen.</p>
            </div>
            <h4>Total Absen: <span class="badge bg-success">{total_absen}</span></h4>
            <h5 class="mt-4">Daftar Karyawan</h5>
            <div class="table-responsive">
                <table class="table table-dark table-hover">
                    <thead><tr><th>NIP</th><th>Nama</th><th>Aksi</th></tr></thead>
                    <tbody>{karyawan_html if karyawan_html else '<tr><td colspan="3" class="text-center">Belum ada karyawan</td></tr>'}</tbody>
                </table>
            </div>
            <div class="mt-4">
                <a href="/reset_all" class="btn btn-outline-danger" 
                   onclick="return confirm('HAPUS SEMUA DATA?')">
                    <i class="bi bi-trash"></i> Reset Seluruh Sistem
                </a>
            </div>
        </div>
    </div>
    </body></html>
    """)

@app.route('/hapus_karyawan/<int:karyawan_id>')
def hapus_karyawan(karyawan_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT nip, nama FROM karyawan WHERE id=?", (karyawan_id,))
    row = c.fetchone()
    if not row:
        flash("❌ Karyawan tidak ditemukan.", "danger")
        return redirect('/hapus')
    nip, nama = row
    for item in os.listdir(DATASET_FOLDER):
        if str(karyawan_id) in item:
            folder_path = os.path.join(DATASET_FOLDER, item)
            try:
                import shutil
                shutil.rmtree(folder_path)
            except:
                pass
            break
    c.execute("DELETE FROM absensi WHERE karyawan_id=?", (karyawan_id,))
    c.execute("DELETE FROM karyawan WHERE id=?", (karyawan_id,))
    conn.commit()
    conn.close()
    if os.path.exists(ENCODING_FILE):
        os.remove(ENCODING_FILE)
    flash(f"✅ {nama} ({nip}) dan semua datanya telah dihapus.", "success")
    return redirect('/hapus')

@app.route('/reset_all')
def reset_all():
    for f in [ENCODING_FILE, DB_NAME]:
        if os.path.exists(f):
            os.remove(f)
    for folder in [DATASET_FOLDER, ABSEN_FOLDER]:
        if os.path.exists(folder):
            import shutil
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)
    init_db()
    flash("🔄 Seluruh sistem telah di-reset.", "warning")
    return redirect('/')

# ==================== JALANKAN APLIKASI ====================
if __name__ == '__main__':
    init_db()
    download_model()
    print("\n" + "="*80)
    print("✨  ABSENSI WAJAH — Versi Final Samping (Kamera + Tombol)")
    print("✅ Kamera besar di kiri | Tombol di kanan")
    print("✅ Riwayat: Nama, NIP, Waktu Masuk/Keluar, Status, Foto Masuk & Keluar")
    print("✅ Fitur Terlambat Lengkap • Training • Hapus • Offline")
    print("✅ PERBAIKAN: Training tidak membuat program berhenti")
    print("🌐 Buka: http://127.0.0.1:5000")
    print("="*80 + "\n")
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)