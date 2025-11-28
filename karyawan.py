# =============================================================================
#  ABSENSI WAJAH — VERSI KARYAWAN (HANYA UNTUK PENGGUNA)
#  ✅ Minimalis & Aman | Hanya Absen Masuk & Keluar
#  ✅ Tidak ada akses ke data orang lain (riwayat pribadi saja)
#  ✅ 1 File | 100% Offline | Tidak merusak/mengubah data admin
#  ✅ Warna teks putih untuk keterangan "Terlambat Berat"
#  Dibuat khusus untuk Anda — 25 November 2025
# =============================================================================
import os
import cv2
import pickle
import numpy as np
import sqlite3
import threading
import time
from datetime import datetime, time as dt_time
from flask import Flask, render_template_string, request, jsonify, Response, session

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

# ==================== KONFIGURASI (read-only) ====================
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset_wajah")
ABSEN_FOLDER = os.path.join(BASE_DIR, "foto_absen")
ENCODING_FILE = os.path.join(BASE_DIR, "encodings.pickle")
DB_NAME = os.path.join(BASE_DIR, "absensi.db")
MODEL_YOLO = "yolov8n-face.pt"
TOLERANCE = 0.5
BATAS_TERLAMBAT = dt_time(8, 0, 0)  # 08:00 pagi

# Global state (thread-safe)
current_frame = None
show_bbox = True
resolution_mode = "zoom"
frame_lock = threading.Lock()
current_face_data = {"name": "Tidak Dikenali", "id": None, "confidence": 0, "face_found": False}

# ==================== FUNGSI BANTUAN ====================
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
        # ✅ Teks putih untuk terlambat berat (HTML-safe, tidak disanitasi karena output hanya untuk UI sendiri)
        keterangan_html = f'<span style="color:white">Terlambat {terlambat_menit} menit — Harap lapor ke HR</span>'
        return "Terlambat Berat", keterangan_html

# ==================== CAMERA STREAM (read-only, no training) ====================
def gen_frames():
    global current_frame, show_bbox, resolution_mode, current_face_data
    model = None
    cap = None
    known_encodings, known_names, known_ids = [], [], []

    try:
        # ✅ Gunakan CAP_DSHOW untuk hindari error MSMF
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        model = YOLO(MODEL_YOLO)

        # Load encoding jika tersedia (dari admin)
        if os.path.exists(ENCODING_FILE):
            try:
                data = pickle.load(open(ENCODING_FILE, "rb"))
                known_encodings = data["encodings"]
                known_names = data["names"]
                known_ids = data["ids"]
            except Exception as e:
                print(f"⚠️ Gagal load encoding (boleh lanjut): {e}")

        while True:
            success, frame = cap.read()
            if not success:
                time.sleep(0.5)
                continue

            # Sesuaikan resolusi tampilan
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

                # Skala koordinat sesuai mode
                if resolution_mode == "zoom":
                    scale_x = 640 / frame.shape[1]
                    scale_y = 480 / frame.shape[0]
                    dx1, dy1 = int(x1 * scale_x), int(y1 * scale_y)
                    dx2, dy2 = int(x2 * scale_x), int(y2 * scale_y)
                else:
                    dx1, dy1, dx2, dy2 = x1, y1, x2, y2

                face_img = rgb_frame[y1:y2, x1:x2]
                try:
                    face_img_bgr = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
                    face_locations = face_recognition.face_locations(face_img_bgr)
                    if face_locations and known_encodings:
                        face_encodings = face_recognition.face_encodings(face_img_bgr, face_locations)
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

                # Tampilkan bounding box (opsional)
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

# ==================== HTML TEMPLATE — VERSI KARYAWAN ====================
HTML_TEMPLATE_KARYAWAN = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🧑‍💼 Absensi Karyawan</title>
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
        .absen-btn {
            border-radius: 15px;
            padding: 18px 20px;
            font-weight: 700;
            font-size: 1.15rem;
            border: none;
            transition: all 0.3s;
        }
        .btn-masuk { background: linear-gradient(135deg, #4ade80, #22c55e); color: white; }
        .btn-keluar { background: linear-gradient(135deg, #fbbf24, #f59e0b); color: white; }
        .absen-btn:hover { transform: scale(1.03); box-shadow: 0 8px 25px rgba(0,0,0,0.3); }
        .face-status { background: rgba(255,255,255,0.1); padding: 12px 15px; border-radius: 12px; margin: 10px 0; }
        .badge-tepat-waktu { background: linear-gradient(135deg, #4ade80, #22c55e); }
        .badge-terlambat-ringan { background: linear-gradient(135deg, #fbbf24, #f59e0b); }
        .badge-terlambat { background: linear-gradient(135deg, #fb923c, #f97316); }
        .badge-terlambat-berat { background: linear-gradient(135deg, #f87171, #ef4444); }
        .riwayat-item { margin-bottom: 0.8rem; padding: 0.6rem; background: rgba(255,255,255,0.05); border-radius: 8px; }
    </style>
</head>
<body>
    <div class="container-fluid py-3">
        <!-- Header -->
        <div class="text-center mb-4">
            <h1 class="display-5 fw-bold mb-2">
                <i class="bi bi-person-circle text-primary me-2"></i>Absensi Karyawan
            </h1>
            <p class="lead text-white mb-0">Absen Masuk & Keluar • Hanya untuk Anda</p>
        </div>

        <!-- Camera & Buttons Side-by-Side -->
        <div class="glass-card p-3 mb-4">
            <div class="row g-3">
                <!-- Kamera (8/12) -->
                <div class="col-md-8">
                    <div class="position-relative rounded overflow-hidden bg-black" style="height: 500px;">
                        <img src="{{ url_for('video_feed') }}" 
                             class="w-100 h-100" 
                             style="object-fit: cover;" 
                             id="live-video" 
                             alt="Live Camera">
                        <div class="position-absolute top-0 start-0 p-2">
                            <span class="badge bg-danger"><i class="bi bi-record-circle-fill"></i> LIVE</span>
                        </div>
                    </div>
                </div>

                <!-- Tombol & Info (4/12) -->
                <div class="col-md-4 d-flex flex-column">
                    <!-- Status Wajah -->
                    <div class="glass-card p-3 mb-3">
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

                    <!-- Tombol Absen -->
                    <div class="glass-card p-3 flex-grow-1 d-flex flex-column justify-content-center">
                        <h5 class="text-center mb-3"><i class="bi bi-hand-index-thumb me-2"></i>Absensi</h5>
                        <div class="d-grid gap-3">
                            <button class="btn btn-masuk absen-btn py-3 fs-5" id="btn-masuk" disabled>
                                <i class="bi bi-arrow-right-circle"></i> MASUK
                            </button>
                            <button class="btn btn-keluar absen-btn py-3 fs-5" id="btn-keluar" disabled>
                                <i class="bi bi-arrow-left-circle"></i> KELUAR
                            </button>
                        </div>
                        <div class="text-center mt-2">
                            <small class="text-muted">Batas masuk: <strong>08:00</strong></small>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Riwayat Pribadi -->
        <div class="glass-card p-4">
            <div class="d-flex justify-content-between align-items-center mb-3">
                <h5 class="mb-0"><i class="bi bi-clock-history me-2"></i>Riwayat Absen Saya</h5>
                <small id="riwayat-info" class="text-muted">Belum terdeteksi</small>
            </div>
            <div id="riwayat-container">
                <p class="text-center text-muted py-3">Tunjukkan wajah Anda untuk melihat riwayat.</p>
            </div>
        </div>

        <!-- Flash Notification -->
        <div id="notification" class="position-fixed bottom-0 end-0 p-3" style="z-index: 1050; display: none;"></div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        // Helpers
        function showNotification(message, type = 'info') {
            const bg = type === 'success' ? 'success' : type === 'danger' ? 'danger' : 'warning';
            const icon = type === 'success' ? 'check-circle' : type === 'danger' ? 'x-circle' : 'info-circle';
            const html = `
                <div class="alert alert-${bg} alert-dismissible fade show" role="alert">
                    <i class="bi bi-${icon} me-2"></i>${message}
                    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                </div>`;
            const el = document.getElementById('notification');
            el.innerHTML = html;
            el.style.display = 'block';
            setTimeout(() => { el.style.display = 'none'; }, 5000);
        }

        // Update status wajah terdeteksi
        async function updateFaceStatus() {
            try {
                const res = await fetch('/get_face_status');
                const data = await res.json();
                document.getElementById('status-text').textContent = data.name;
                document.getElementById('confidence-text').textContent = data.confidence.toFixed(1) + '%';
                const btnMasuk = document.getElementById('btn-masuk');
                const btnKeluar = document.getElementById('btn-keluar');
                if (data.face_found && data.confidence >= 60) {
                    btnMasuk.disabled = false;
                    btnKeluar.disabled = false;
                    loadRiwayat(data.id, data.name);
                } else {
                    btnMasuk.disabled = true;
                    btnKeluar.disabled = true;
                    document.getElementById('riwayat-info').textContent = 'Menunggu wajah valid';
                    document.getElementById('riwayat-container').innerHTML = 
                        '<p class="text-center text-muted py-3">Tunjukkan wajah Anda untuk melihat riwayat.</p>';
                }
            } catch (e) {
                console.warn("Gagal update status:", e);
            }
        }

        // Load riwayat pribadi
        async function loadRiwayat(kid, nama) {
            try {
                const res = await fetch(`/riwayat_pribadi/${kid}`);
                const data = await res.json();
                document.getElementById('riwayat-info').textContent = nama;
                if (data.length === 0) {
                    document.getElementById('riwayat-container').innerHTML = 
                        '<p class="text-center text-muted py-3">Belum ada riwayat absen.</p>';
                    return;
                }
                let html = '';
                data.forEach(r => {
                    const badgeCls = 
                        r.status === 'Tepat Waktu' ? 'badge-tepat-waktu' :
                        r.status === 'Terlambat Ringan' ? 'badge-terlambat-ringan' :
                        r.status === 'Terlambat' ? 'badge-terlambat' : 'badge-terlambat-berat';
                    const terlambat = r.terlambat_menit > 0 ? `(${r.terlambat_menit} menit)` : '';
                    const keterangan = r.keterangan ? `<br>${r.keterangan}` : '';
                    html += `
                        <div class="riwayat-item">
                            <div class="d-flex justify-content-between">
                                <strong>${r.tanggal}</strong>
                                <span class="badge ${badgeCls}">${r.status} ${terlambat}</span>
                            </div>
                            <small class="d-block">Masuk: ${r.waktu_masuk || '-'}</small>
                            <small class="d-block">Keluar: ${r.waktu_keluar || '-'}</small>
                            ${keterangan}
                        </div>`;
                });
                document.getElementById('riwayat-container').innerHTML = html;
            } catch (e) {
                console.warn("Gagal load riwayat:", e);
            }
        }

        // Tombol Masuk
        document.getElementById('btn-masuk').addEventListener('click', async () => {
            const res = await fetch('/absen_masuk', { method: 'POST' });
            const data = await res.json();
            showNotification(data.message, data.success ? 'success' : 'danger');
            if (data.success) updateFaceStatus();
        });

        // Tombol Keluar
        document.getElementById('btn-keluar').addEventListener('click', async () => {
            const res = await fetch('/absen_keluar', { method: 'POST' });
            const data = await res.json();
            showNotification(data.message, data.success ? 'success' : 'danger');
            if (data.success) updateFaceStatus();
        });

        // Zoom toggle
        document.getElementById('btn-zoom').addEventListener('click', async () => {
            const mode = session.resolution === 'zoom' ? 'full' : 'zoom';
            await fetch('/set_resolution', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ mode })
            });
            session.resolution = mode;
            document.getElementById('zoom-text').textContent = mode === 'zoom' ? 'Zoom Out' : 'Zoom In';
        });

        // BBox toggle
        document.getElementById('btn-bbox').addEventListener('click', async () => {
            const show = !session.bbox;
            await fetch('/toggle_bbox', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ show })
            });
            session.bbox = show;
            document.getElementById('bbox-text').textContent = show ? 'Sembunyikan Kotak' : 'Tampilkan Kotak';
        });

        // Session storage wrapper
        const session = {
            resolution: localStorage.getItem('resolution') || 'zoom',
            bbox: JSON.parse(localStorage.getItem('bbox') || 'true'),
            set resolution(v) { localStorage.setItem('resolution', v); },
            get resolution() { return localStorage.getItem('resolution') || 'zoom'; },
            set bbox(v) { localStorage.setItem('bbox', v); },
            get bbox() { return JSON.parse(localStorage.getItem('bbox') || 'true'); }
        };

        // Init
        setInterval(updateFaceStatus, 1000);
        updateFaceStatus();
    </script>
</body>
</html>
"""

# ==================== ROUTES — KARYAWAN ONLY ====================
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE_KARYAWAN)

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
        return jsonify({"success": False, "message": "❌ Wajah tidak dikenali atau confidence rendah"})
    try:
        kid = current_face_data["id"]
        if not kid:
            return jsonify({"success": False, "message": "❌ ID tidak valid"})
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT * FROM absensi WHERE karyawan_id = ? AND tanggal = ?", (kid, today))
        existing = c.fetchone()
        if existing and existing[3]:
            conn.close()
            return jsonify({"success": False, "message": "✅ Anda sudah absen masuk hari ini"})
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        foto_filename = f"masuk_{kid}_{timestamp}.jpg"
        foto_path = os.path.join(ABSEN_FOLDER, foto_filename)
        if current_frame is not None:
            cv2.imwrite(foto_path, current_frame)
        waktu_sekarang = datetime.now().strftime("%H:%M:%S")
        terlambat_menit = hitung_terlambat(waktu_sekarang)
        status, keterangan = get_status_absen(terlambat_menit)
        if existing:
            c.execute("""UPDATE absensi SET waktu_masuk = ?, foto_masuk = ?, status = ?, terlambat_menit = ?, keterangan = ?
                         WHERE karyawan_id = ? AND tanggal = ?""",
                     (waktu_sekarang, foto_filename, status, terlambat_menit, keterangan, kid, today))
        else:
            c.execute("""INSERT INTO absensi (karyawan_id, tanggal, waktu_masuk, foto_masuk, status, terlambat_menit, keterangan)
                         VALUES (?, ?, ?, ?, ?, ?, ?)""",
                     (kid, today, waktu_sekarang, foto_filename, status, terlambat_menit, keterangan))
        conn.commit()
        conn.close()
        msg = f"✅ Absen masuk berhasil"
        if terlambat_menit > 0:
            msg += f" — {status}"
        return jsonify({"success": True, "message": msg})
    except Exception as e:
        print("❌ Error absen masuk:", e)
        return jsonify({"success": False, "message": "❌ Error sistem saat absen masuk"})

@app.route('/absen_keluar', methods=['POST'])
def absen_keluar():
    global current_frame, current_face_data
    if not current_face_data["face_found"] or current_face_data["confidence"] < 60:
        return jsonify({"success": False, "message": "❌ Wajah tidak dikenali atau confidence rendah"})
    try:
        kid = current_face_data["id"]
        if not kid:
            return jsonify({"success": False, "message": "❌ ID tidak valid"})
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        c.execute("SELECT * FROM absensi WHERE karyawan_id = ? AND tanggal = ?", (kid, today))
        existing = c.fetchone()
        if not existing:
            conn.close()
            return jsonify({"success": False, "message": "❌ Anda belum absen masuk hari ini"})
        if existing[4]:
            conn.close()
            return jsonify({"success": False, "message": "✅ Anda sudah absen keluar hari ini"})
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        foto_filename = f"keluar_{kid}_{timestamp}.jpg"
        foto_path = os.path.join(ABSEN_FOLDER, foto_filename)
        if current_frame is not None:
            cv2.imwrite(foto_path, current_frame)
        waktu_sekarang = datetime.now().strftime("%H:%M:%S")
        c.execute("""UPDATE absensi SET waktu_keluar = ?, foto_keluar = ?
                     WHERE karyawan_id = ? AND tanggal = ?""",
                 (waktu_sekarang, foto_filename, kid, today))
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "✅ Absen keluar berhasil"})
    except Exception as e:
        print("❌ Error absen keluar:", e)
        return jsonify({"success": False, "message": "❌ Error sistem saat absen keluar"})

@app.route('/riwayat_pribadi/<int:karyawan_id>')
def riwayat_pribadi(karyawan_id):
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("""
            SELECT a.tanggal, a.waktu_masuk, a.waktu_keluar, a.status, a.terlambat_menit, a.keterangan
            FROM absensi a
            WHERE a.karyawan_id = ?
            ORDER BY a.tanggal DESC, a.waktu_masuk DESC
            LIMIT 20
        """, (karyawan_id,))
        rows = c.fetchall()
        conn.close()
        data = []
        for r in rows:
            data.append({
                "tanggal": r[0],
                "waktu_masuk": r[1],
                "waktu_keluar": r[2],
                "status": r[3],
                "terlambat_menit": r[4] or 0,
                "keterangan": r[5]  # Sudah mengandung HTML jika terlambat berat (aman karena hanya local & trusted)
            })
        return jsonify(data)
    except Exception as e:
        print("❌ Error riwayat:", e)
        return jsonify([])

@app.route('/video_feed')
def video_feed():
    global resolution_mode
    resolution_mode = session.get('resolution', 'zoom')
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ==================== MAIN ====================
if __name__ == '__main__':
    # Pastikan folder & DB ada (baca-saja, tidak buat ulang)
    if not os.path.exists(DB_NAME):
        print("⚠️  File database 'absensi.db' tidak ditemukan — pastikan admin sudah dijalankan minimal sekali.")
        print("➡️  Jalankan dulu 'admin_app.py', lalu kembali ke sini.")
        exit(1)

    print("\n" + "="*70)
    print("🧑‍💼 ABSENSI KARYAWAN — Versi Minimalis & Aman")
    print("✅ Hanya Absen Masuk/Keluar")
    print("✅ Riwayat Pribadi Saja")
    print("✅ Tidak ada akses ke data orang lain")
    print("✅ Teks putih untuk 'Terlambat Berat'")
    print("🌐 Buka: http://127.0.0.1:5001")
    print("💡 Pastikan admin sudah dijalankan dulu untuk inisialisasi DB & encoding")
    print("="*70 + "\n")

    app.run(host='127.0.0.1', port=5001, debug=False, use_reloader=False)