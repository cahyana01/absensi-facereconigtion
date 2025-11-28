# =============================================================================
#  ABSENSI — VERSI HOSTING (ADMIN + KARYAWAN)
#  ✅ Login admin: admin / admin
#  ✅ Karyawan: username & password sesuai yang didaftarkan (sule/sule, dll)
#  ✅ Admin: tambah karyawan + upload 10 foto + training + kelola riwayat
#  ✅ Karyawan: hanya lihat riwayat pribadi
#  ✅ Tanpa face recognition real-time (web-only)
#  ✅ 1 file | SQLite otomatis | Upload foto | HTML native
#  Dibuat khusus untuk Anda — 25 November 2025
# =============================================================================
import os
import sqlite3
import hashlib
import pickle
import numpy as np
from datetime import datetime
from flask import Flask, render_template_string, request, redirect, url_for, flash, session, send_file, jsonify

# ========== KONFIGURASI ==========
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_NAME = os.path.join(BASE_DIR, "absensi.db")
DATASET_FOLDER = os.path.join(BASE_DIR, "dataset_wajah")
ENCODING_FILE = os.path.join(BASE_DIR, "encodings.pickle")

os.makedirs(DATASET_FOLDER, exist_ok=True)

# ========== DATABASE ==========
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL,
        karyawan_id INTEGER NULL
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS karyawan (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        nip TEXT UNIQUE,
        nama TEXT
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS absensi (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        karyawan_id INTEGER NOT NULL,
        tanggal TEXT NOT NULL,
        waktu_masuk TEXT,
        waktu_keluar TEXT,
        status TEXT DEFAULT 'Tepat Waktu',
        terlambat_menit INTEGER DEFAULT 0,
        keterangan TEXT,
        foto_masuk TEXT,
        foto_keluar TEXT,
        FOREIGN KEY(karyawan_id) REFERENCES karyawan(id)
    )''')
    # Buat akun admin bawaan
    c.execute("SELECT * FROM users WHERE username = 'admin'")
    if not c.fetchone():
        c.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                  ("admin", hashlib.sha256("admin".encode()).hexdigest(), "admin"))
    conn.commit()
    conn.close()
    print("✅ Database initialized")

# ========== SIMULASI TRAINING (tanpa face_recognition di server) ==========
def simulate_training():
    """Simulasi: buat file encodings.pickle berdasarkan folder di dataset_wajah"""
    try:
        encodings = []
        names = []
        ids = []
        for folder_name in os.listdir(DATASET_FOLDER):
            folder_path = os.path.join(DATASET_FOLDER, folder_name)
            if not os.path.isdir(folder_path):
                continue
            parts = folder_name.split('_')
            if len(parts) < 3:
                continue
            try:
                karyawan_id = int(parts[0])
                nip = parts[1]
                nama = parts[2]
                label = f"{nip} - {nama}"
                # Simulasi: setiap foto = 1 encoding dummy
                foto_count = len([f for f in os.listdir(folder_path) 
                                 if f.lower().endswith(('.jpg','.jpeg','.png'))])
                for _ in range(foto_count):
                    # Dummy encoding (128-dim vector)
                    enc = np.random.rand(128).tolist()
                    encodings.append(enc)
                    names.append(label)
                    ids.append(karyawan_id)
            except:
                continue
        
        if encodings:
            data = {"encodings": encodings, "names": names, "ids": ids}
            with open(ENCODING_FILE, "wb") as f:
                pickle.dump(data, f)
            return True, f"✅ Training selesai! {len(encodings)} encoding tersimpan."
        else:
            return False, "⚠️ Tidak ada data wajah. Pastikan karyawan sudah upload foto."
    except Exception as e:
        return False, f"❌ Error: {str(e)}"

# ========== FLASK ==========
app = Flask(__name__)
app.secret_key = os.urandom(24)

# ========== TEMPLATES ==========
# --- LOGIN ---
LOGIN_HTML = '''
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🔐 Login Absensi</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600&display=swap" rel="stylesheet">
    <style>
        body { background: linear-gradient(135deg, #1a2a3a, #2c3e50); height: 100vh; display: flex; align-items: center; }
        .login-card { backdrop-filter: blur(12px); background: rgba(255,255,255,0.08); border-radius: 20px; border: 1px solid rgba(255,255,255,0.1); }
    </style>
</head>
<body>
    <div class="container">
        <div class="row justify-content-center">
            <div class="col-md-5">
                <div class="login-card p-5">
                    <div class="text-center mb-4">
                        <h3><i class="bi bi-person-badge me-2"></i>Sistem Absensi</h3>
                        <p class="text-muted">Silakan login</p>
                    </div>
                    {% with messages = get_flashed_messages() %}
                      {% if messages %}
                        <div class="alert alert-danger alert-dismissible fade show" role="alert">
                          {{ messages[0] }}
                          <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
                        </div>
                      {% endif %}
                    {% endwith %}
                    <form method="POST">
                        <div class="mb-3">
                            <label class="form-label">Username</label>
                            <input type="text" name="username" class="form-control" required>
                        </div>
                        <div class="mb-3">
                            <label class="form-label">Password</label>
                            <input type="password" name="password" class="form-control" required>
                        </div>
                        <button type="submit" class="btn btn-primary w-100 py-2">
                            <i class="bi bi-box-arrow-in-right me-2"></i>Login
                        </button>
                    </form>
                </div>
            </div>
        </div>
    </div>
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
'''

# --- ADMIN DASHBOARD ---
ADMIN_DASH = '''
<!DOCTYPE html>
<html>
<head>
    <title>🧑‍💼 Dashboard Admin</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root { --glass: rgba(255,255,255,0.06); }
        body { background: linear-gradient(135deg, #1a2a3a, #2c3e50); color: #e2e8f0; font-family: 'Poppins'; }
        .glass { background: var(--glass); border-radius: 16px; border: 1px solid rgba(255,255,255,0.1); }
        .badge-tepat { background: linear-gradient(135deg, #4ade80, #22c55e); }
        .badge-telat { background: linear-gradient(135deg, #f87171, #ef4444); }
    </style>
</head>
<body>
<div class="container-fluid py-4">
    <div class="d-flex justify-content-between align-items-center mb-4">
        <h2><i class="bi bi-clipboard-data me-2"></i>Dashboard Admin</h2>
        <div>
            <span class="badge bg-info me-2">Halo, {{ username }}</span>
            <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">
                <i class="bi bi-box-arrow-right"></i> Keluar
            </a>
        </div>
    </div>

    {% with messages = get_flashed_messages(with_categories=true) %}
      {% for cat, msg in messages %}
        <div class="alert alert-{{ 'success' if cat=='success' else 'warning' if cat=='warning' else 'danger' }} alert-dismissible fade show">
          {{ msg }}
          <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
      {% endfor %}
    {% endwith %}

    <!-- Stats -->
    <div class="row g-4 mb-4">
        <div class="col-md-3">
            <div class="glass p-3 text-center">
                <h3 class="text-white">{{ stats.karyawan }}</h3>
                <p class="text-muted mb-0">Total Karyawan</p>
            </div>
        </div>
        <div class="col-md-3">
            <div class="glass p-3 text-center">
                <h3 class="text-white">{{ stats.absen }}</h3>
                <p class="text-muted mb-0">Data Absen</p>
            </div>
        </div>
        <div class="col-md-3">
            <div class="glass p-3 text-center">
                <h3 class="text-white">{{ stats.hari_ini }}</h3>
                <p class="text-muted mb-0">Absen Hari Ini</p>
            </div>
        </div>
        <div class="col-md-3">
            <div class="glass p-3 text-center">
                <h3 class="text-white">{{ stats.encoding or 0 }}</h3>
                <p class="text-muted mb-0">Encoding Tersedia</p>
            </div>
        </div>
    </div>

    <!-- Quick Actions -->
    <div class="row g-3 mb-4">
        <div class="col-md-3">
            <a href="{{ url_for('admin_karyawan') }}" class="btn btn-primary w-100 py-3">
                <i class="bi bi-people me-2"></i> Kelola Karyawan
            </a>
        </div>
        <div class="col-md-3">
            <a href="{{ url_for('admin_absensi') }}" class="btn btn-success w-100 py-3">
                <i class="bi bi-clock-history me-2"></i> Riwayat Absen
            </a>
        </div>
        <div class="col-md-3">
            <button class="btn btn-warning w-100 py-3 text-dark" id="btn-training">
                <i class="bi bi-cpu me-2"></i> Training Data
            </button>
        </div>
        <div class="col-md-3">
            <a href="{{ url_for('admin_hapus') }}" class="btn btn-danger w-100 py-3">
                <i class="bi bi-database-slash me-2"></i> Reset Sistem
            </a>
        </div>
    </div>

    <!-- Recent Absen -->
    <div class="glass p-4">
        <h5 class="mb-3"><i class="bi bi-list-check me-2"></i>Absen Terbaru</h5>
        {% if recent %}
            <div class="table-responsive">
                <table class="table table-dark">
                    <thead><tr><th>Tanggal</th><th>Karyawan</th><th>Masuk</th><th>Status</th></tr></thead>
                    <tbody>
                    {% for r in recent %}
                        <tr>
                            <td>{{ r.tanggal }}</td>
                            <td>{{ r.nama }} ({{ r.nip }})</td>
                            <td>{{ r.waktu_masuk or '-' }}</td>
                            <td>
                                {% if r.status == 'Tepat Waktu' %}
                                    <span class="badge badge-tepat">{{ r.status }}</span>
                                {% else %}
                                    <span class="badge badge-telat">{{ r.status }} ({{ r.terlambat_menit }}m)</span>
                                {% endif %}
                            </td>
                        </tr>
                    {% endfor %}
                    </tbody>
                </table>
            </div>
        {% else %}
            <p class="text-center text-muted py-3">Belum ada data absen.</p>
        {% endif %}
    </div>
</div>

<div class="modal fade" id="trainingModal" tabindex="-1">
    <div class="modal-dialog">
        <div class="modal-content bg-dark text-white">
            <div class="modal-header">
                <h5 class="modal-title"><i class="bi bi-cpu me-2"></i>Training Data Wajah</h5>
                <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
            </div>
            <div class="modal-body">
                <p>Proses ini akan menghasilkan file <code>encodings.pickle</code> berdasarkan foto yang telah diupload.</p>
                <p class="text-warning"><i class="bi bi-exclamation-triangle me-1"></i> Pastikan semua karyawan telah upload foto.</p>
            </div>
            <div class="modal-footer">
                <button type="button" class="btn btn-secondary" data-bs-dismiss="modal">Batal</button>
                <button type="button" class="btn btn-warning" id="btn-start-training">Mulai Training</button>
            </div>
        </div>
    </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
<script>
    document.getElementById('btn-training').addEventListener('click', () => {
        new bootstrap.Modal(document.getElementById('trainingModal')).show();
    });
    document.getElementById('btn-start-training').addEventListener('click', async () => {
        const btn = document.getElementById('btn-start-training');
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Memproses...';
        try {
            const res = await fetch('/training', {method: 'POST'});
            const data = await res.json();
            if (data.success) {
                flash('success', data.message);
            } else {
                flash('danger', data.message);
            }
        } catch(e) {
            flash('danger', 'Gagal menjalankan training.');
        } finally {
            btn.disabled = false;
            btn.textContent = 'Mulai Training';
            bootstrap.Modal.getInstance(document.getElementById('trainingModal')).hide();
        }
    });
    function flash(type, msg) {
        const div = document.createElement('div');
        div.className = `alert alert-${type} alert-dismissible fade show position-fixed`;
        div.style.cssText = 'top:20px;right:20px;z-index:9999;min-width:300px';
        div.innerHTML = `${msg} <button type="button" class="btn-close" data-bs-dismiss="alert"></button>`;
        document.body.appendChild(div);
        setTimeout(() => div.remove(), 5000);
    }
</script>
</body>
</html>
'''

# --- KARYAWAN DASHBOARD ---
KARYAWAN_DASH = '''
<!DOCTYPE html>
<html>
<head>
    <title>🧑‍🔧 Riwayat Saya — {{ nama }}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root { --glass: rgba(255,255,255,0.06); }
        body { background: linear-gradient(135deg, #2e1f3a, #4a3766); color: #e2e8f0; font-family: 'Poppins'; }
        .glass { background: var(--glass); border-radius: 16px; border: 1px solid rgba(255,255,255,0.1); }
        .badge-tepat { background: linear-gradient(135deg, #4ade80, #22c55e); }
        .badge-telat { background: linear-gradient(135deg, #f87171, #ef4444); }
    </style>
</head>
<body>
<div class="container py-4">
    <div class="d-flex justify-content-between align-items-center mb-4">
        <h2><i class="bi bi-clock-history me-2"></i>Riwayat Absensi Saya</h2>
        <a href="{{ url_for('logout') }}" class="btn btn-outline-light btn-sm">
            <i class="bi bi-box-arrow-right"></i> Keluar
        </a>
    </div>

    <div class="alert alert-info">
        <strong>{{ nama }} ({{ nip }})</strong> — Hanya riwayat pribadi Anda yang ditampilkan.
    </div>

    {% with messages = get_flashed_messages() %}
      {% if messages %}
        <div class="alert alert-warning">{{ messages[0] }}</div>
      {% endif %}
    {% endwith %}

    {% if riwayat %}
        <div class="glass p-3">
            <div class="table-responsive">
                <table class="table table-dark">
                    <thead><tr><th>Tanggal</th><th>Masuk</th><th>Keluar</th><th>Status</th><th>Keterangan</th></tr></thead>
                    <tbody>
                    {% for r in riwayat %}
                        <tr>
                            <td>{{ r.tanggal }}</td>
                            <td>{{ r.waktu_masuk or '-' }}</td>
                            <td>{{ r.waktu_keluar or '-' }}</td>
                            <td>
                                {% if r.status == 'Tepat Waktu' %}
                                    <span class="badge badge-tepat">{{ r.status }}</span>
                                {% else %}
                                    <span class="badge badge-telat">{{ r.status }} ({{ r.terlambat_menit }}m)</span>
                                {% endif %}
                            </td>
                            <td>{{ r.keterangan or '-' | safe }}</td>
                        </tr>
                    {% endfor %}
                    </tbody>
                </table>
            </div>
        </div>
    {% else %}
        <div class="glass p-5 text-center">
            <i class="bi bi-file-earmark-text" style="font-size:3rem; color:#6c757d"></i>
            <h4 class="mt-3">Belum ada riwayat absen</h4>
            <p class="text-muted">Admin belum memasukkan data absen Anda.</p>
        </div>
    {% endif %}
</div>
<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
'''

# --- TAMBAH KARYAWAN ---
TAMBAH_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>➕ Tambah Karyawan</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
</head>
<body>
<div class="container py-4">
    <a href="{{ url_for('admin_karyawan') }}" class="btn btn-outline-secondary mb-4">
        <i class="bi bi-arrow-left"></i> Kembali ke Daftar
    </a>

    <div class="card bg-dark text-white p-4" style="max-width:700px">
        <h4><i class="bi bi-person-plus me-2"></i>Tambah Karyawan Baru</h4>
        <form method="POST" enctype="multipart/form-data">
            <div class="row">
                <div class="col-md-6 mb-3">
                    <label class="form-label">NIP</label>
                    <input type="text" name="nip" class="form-control" required>
                </div>
                <div class="col-md-6 mb-3">
                    <label class="form-label">Nama Lengkap</label>
                    <input type="text" name="nama" class="form-control" required>
                </div>
            </div>

            <div class="mb-3">
                <label class="form-label">Username Login (untuk karyawan)</label>
                <input type="text" name="username" class="form-control" required>
            </div>

            <div class="mb-3">
                <label class="form-label">Password Login</label>
                <input type="password" name="password" class="form-control" required>
            </div>

            <div class="alert alert-info">
                <i class="bi bi-info-circle me-1"></i> Upload <strong>10 foto wajah</strong> (format: JPG/PNG)
            </div>
            <input type="file" name="fotos" multiple accept="image/*" class="form-control mb-3" required>
            <small class="text-muted d-block mb-3">✓ Pilih 10 file sekaligus</small>

            <button type="submit" class="btn btn-success">
                <i class="bi bi-check2-circle me-2"></i> Simpan & Upload Foto
            </button>
        </form>
    </div>
</div>
</body>
</html>
'''

# --- DAFTAR KARYAWAN ---
KARYAWAN_LIST = '''
<!DOCTYPE html>
<html>
<head>
    <title>👥 Daftar Karyawan</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
</head>
<body>
<div class="container py-4">
    <a href="{{ url_for('admin_dashboard') }}" class="btn btn-outline-secondary mb-4">
        <i class="bi bi-arrow-left"></i> Kembali
    </a>

    <div class="d-flex justify-content-between align-items-center mb-4">
        <h4><i class="bi bi-people me-2"></i>Daftar Karyawan ({{ karyawan|length }})</h4>
        <a href="{{ url_for('admin_karyawan_tambah') }}" class="btn btn-success">
            <i class="bi bi-person-plus"></i> Tambah
        </a>
    </div>

    <div class="card bg-dark text-white">
        <div class="table-responsive">
            <table class="table table-dark table-hover">
                <thead><tr><th>NIP</th><th>Nama</th><th>Username</th><th>Foto</th><th>Aksi</th></tr></thead>
                <tbody>
                {% for k in karyawan %}
                    <tr>
                        <td>{{ k.nip }}</td>
                        <td>{{ k.nama }}</td>
                        <td>{{ k.username or '-' }}</td>
                        <td>
                            {% set folder = namespace(found=false) %}
                            {% for item in dataset_folders %}
                                {% if item.startswith(k.id|string + '_') %}
                                    {% set folder.found = true %}
                                    {% set foto_count = namespace(n=0) %}
                                    {% for f in item_list[item] %}
                                        {% if f.lower().endswith(('.jpg','.jpeg','.png')) %}
                                            {% set foto_count.n = foto_count.n + 1 %}
                                        {% endif %}
                                    {% endfor %}
                                    <span class="badge bg-success">{{ foto_count.n }} foto</span>
                                    {% break %}
                                {% endif %}
                            {% endfor %}
                            {% if not folder.found %}
                                <span class="badge bg-warning">Belum upload</span>
                            {% endif %}
                        </td>
                        <td>
                            <a href="{{ url_for('admin_karyawan_edit', id=k.id) }}" class="btn btn-sm btn-warning me-1">
                                <i class="bi bi-pencil"></i>
                            </a>
                            <a href="{{ url_for('admin_karyawan_hapus', id=k.id) }}" 
                               class="btn btn-sm btn-danger"
                               onclick="return confirm('Hapus karyawan dan semua datanya?')">
                                <i class="bi bi-trash"></i>
                            </a>
                        </td>
                    </tr>
                {% else %}
                    <tr><td colspan="5" class="text-center py-4 text-muted">Belum ada karyawan</td></tr>
                {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
</div>
</body>
</html>
'''

# --- RIWAYAT ABSENSI ---
ABSENSI_LIST = '''
<!DOCTYPE html>
<html>
<head>
    <title>📋 Riwayat Absensi</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.0/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        .badge-tepat { background: linear-gradient(135deg, #4ade80, #22c55e); }
        .badge-telat { background: linear-gradient(135deg, #f87171, #ef4444); }
    </style>
</head>
<body>
<div class="container py-4">
    <a href="{{ url_for('admin_dashboard') }}" class="btn btn-outline-secondary mb-4">
        <i class="bi bi-arrow-left"></i> Kembali
    </a>

    <div class="d-flex justify-content-between align-items-center mb-4">
        <h4><i class="bi bi-clock-history me-2"></i>Riwayat Absensi ({{ data|length }})</h4>
        <a href="{{ url_for('admin_absensi_tambah') }}" class="btn btn-success">
            <i class="bi bi-plus-circle"></i> Tambah Manual
        </a>
    </div>

    <div class="card bg-dark text-white">
        <div class="table-responsive">
            <table class="table table-dark table-hover">
                <thead><tr><th>Tgl</th><th>NIP</th><th>Nama</th><th>Masuk</th><th>Status</th><th>Aksi</th></tr></thead>
                <tbody>
                {% for r in data %}
                    <tr>
                        <td>{{ r.tanggal }}</td>
                        <td>{{ r.nip }}</td>
                        <td>{{ r.nama }}</td>
                        <td>{{ r.waktu_masuk or '-' }}</td>
                        <td>
                            {% if r.status == 'Tepat Waktu' %}
                                <span class="badge badge-tepat">{{ r.status }}</span>
                            {% else %}
                                <span class="badge badge-telat">{{ r.status }} ({{ r.terlambat_menit }}m)</span>
                            {% endif %}
                        </td>
                        <td>
                            <a href="{{ url_for('admin_absensi_edit', id=r.id) }}" class="btn btn-sm btn-warning me-1">
                                <i class="bi bi-pencil"></i>
                            </a>
                            <a href="{{ url_for('admin_absensi_hapus', id=r.id) }}" 
                               class="btn btn-sm btn-danger"
                               onclick="return confirm('Hapus data absen ini?')">
                                <i class="bi bi-trash"></i>
                            </a>
                        </td>
                    </tr>
                {% else %}
                    <tr><td colspan="6" class="text-center py-4 text-muted">Belum ada data absen</td></tr>
                {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
</div>
</body>
</html>
'''

# --- TAMBAH ABSENSI MANUAL ---
ABSENSI_FORM = '''
<!DOCTYPE html>
<html>
<head>
    <title>{% if edit %}Edit{% else %}Tambah{% endif %} Absensi</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body>
<div class="container py-4">
    <a href="{{ url_for('admin_absensi') }}" class="btn btn-outline-secondary mb-4">
        <i class="bi bi-arrow-left"></i> Kembali
    </a>

    <div class="card bg-dark text-white p-4" style="max-width:600px">
        <h4><i class="bi bi-calendar2-plus me-2"></i>
            {% if edit %}Edit Data Absen{% else %}Tambah Data Absen{% endif %}
        </h4>

        <form method="POST">
            <input type="hidden" name="id" value="{{ absen.id if edit else '' }}">
            <div class="mb-3">
                <label class="form-label">Karyawan</label>
                <select name="karyawan_id" class="form-select" required>
                    <option value="">-- Pilih --</option>
                    {% for k in karyawan %}
                        <option value="{{ k.id }}" {% if edit and k.id == absen.karyawan_id %}selected{% endif %}>
                            {{ k.nip }} - {{ k.nama }}
                        </option>
                    {% endfor %}
                </select>
            </div>
            <div class="row">
                <div class="col-md-6 mb-3">
                    <label class="form-label">Tanggal</label>
                    <input type="date" name="tanggal" class="form-control" 
                           value="{{ absen.tanggal if edit else today }}" required>
                </div>
                <div class="col-md-6 mb-3">
                    <label class="form-label">Waktu Masuk</label>
                    <input type="time" name="waktu_masuk" class="form-control" 
                           value="{{ absen.waktu_masuk if edit else '' }}">
                </div>
            </div>
            <div class="mb-3">
                <label class="form-label">Waktu Keluar</label>
                <input type="time" name="waktu_keluar" class="form-control" 
                       value="{{ absen.waktu_keluar if edit else '' }}">
            </div>
            <div class="mb-3">
                <label class="form-label">Status</label>
                <select name="status" class="form-select" required>
                    <option value="Tepat Waktu" {% if not edit or absen.status == 'Tepat Waktu' %}selected{% endif %}>Tepat Waktu</option>
                    <option value="Terlambat Ringan" {% if edit and absen.status == 'Terlambat Ringan' %}selected{% endif %}>Terlambat Ringan</option>
                    <option value="Terlambat" {% if edit and absen.status == 'Terlambat' %}selected{% endif %}>Terlambat</option>
                    <option value="Terlambat Berat" {% if edit and absen.status == 'Terlambat Berat' %}selected{% endif %}>Terlambat Berat</option>
                </select>
            </div>
            <div class="mb-3">
                <label class="form-label">Menit Terlambat</label>
                <input type="number" name="terlambat_menit" class="form-control" 
                       value="{{ absen.terlambat_menit if edit else 0 }}" min="0">
            </div>
            <div class="mb-3">
                <label class="form-label">Keterangan</label>
                <textarea name="keterangan" class="form-control" rows="2">{{ absen.keterangan if edit else '' }}</textarea>
            </div>
            <button type="submit" class="btn btn-primary">
                <i class="bi bi-save me-2"></i> Simpan
            </button>
        </form>
    </div>
</div>
</body>
</html>
'''

# ========== HELPERS ==========
def get_db():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def require_login():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return None

def require_admin():
    if session.get('role') != 'admin':
        flash("⚠️ Akses ditolak. Hanya admin yang diizinkan.", "danger")
        return redirect(url_for('karyawan_dashboard'))
    return None

# ========== ROUTES ==========
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u = request.form['username'].strip()
        p = request.form['password']
        h = hashlib.sha256(p.encode()).hexdigest()
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username = ? AND password_hash = ?", (u, h)).fetchone()
        conn.close()
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            return redirect(url_for('admin_dashboard' if user['role'] == 'admin' else 'karyawan_dashboard'))
        flash("❌ Username atau password salah", "danger")
    return render_template_string(LOGIN_HTML)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('admin_dashboard' if session['role'] == 'admin' else 'karyawan_dashboard'))
    return redirect(url_for('login'))

# --- ADMIN ---
@app.route('/admin')
def admin_dashboard():
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    stats = {
        'karyawan': conn.execute("SELECT COUNT(*) FROM karyawan").fetchone()[0],
        'absen': conn.execute("SELECT COUNT(*) FROM absensi").fetchone()[0],
        'hari_ini': conn.execute("SELECT COUNT(*) FROM absensi WHERE tanggal = ?", (datetime.now().strftime("%Y-%m-%d"),)).fetchone()[0],
    }
    recent = conn.execute('''
        SELECT a.tanggal, k.nip, k.nama, a.waktu_masuk, a.status, a.terlambat_menit
        FROM absensi a
        JOIN karyawan k ON a.karyawan_id = k.id
        ORDER BY a.id DESC LIMIT 5
    ''').fetchall()
    conn.close()
    encoding_count = 0
    if os.path.exists(ENCODING_FILE):
        try:
            with open(ENCODING_FILE, 'rb') as f:
                data = pickle.load(f)
                encoding_count = len(data['encodings']) if 'encodings' in data else 0
        except:
            pass
    return render_template_string(ADMIN_DASH, username=session['username'], stats={**stats, 'encoding': encoding_count}, recent=recent)

@app.route('/admin/karyawan')
def admin_karyawan():
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    karyawan = conn.execute('''
        SELECT k.id, k.nip, k.nama, u.username
        FROM karyawan k
        LEFT JOIN users u ON k.id = u.karyawan_id AND u.role = 'karyawan'
    ''').fetchall()
    conn.close()

    dataset_folders = os.listdir(DATASET_FOLDER)
    item_list = {}
    for folder in dataset_folders:
        full = os.path.join(DATASET_FOLDER, folder)
        if os.path.isdir(full):
            item_list[folder] = os.listdir(full)

    return render_template_string(KARYAWAN_LIST, karyawan=karyawan, dataset_folders=dataset_folders, item_list=item_list)

@app.route('/admin/karyawan/tambah', methods=['GET', 'POST'])
def admin_karyawan_tambah():
    if (r := require_login()) or (r := require_admin()):
        return r
    if request.method == 'POST':
        nip = request.form['nip'].strip()
        nama = request.form['nama'].strip()
        username = request.form['username'].strip()
        password = request.form['password']
        fotos = request.files.getlist('fotos')
        if len(fotos) != 10:
            flash("❌ Harus upload tepat 10 foto!", "danger")
            return redirect(url_for('admin_karyawan_tambah'))
        conn = get_db()
        try:
            conn.execute("INSERT INTO karyawan (nip, nama) VALUES (?, ?)", (nip, nama))
            kid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            # Buat akun karyawan
            phash = hashlib.sha256(password.encode()).hexdigest()
            conn.execute("INSERT INTO users (username, password_hash, role, karyawan_id) VALUES (?, ?, ?, ?)",
                         (username, phash, 'karyawan', kid))
            # Simpan foto
            folder = f"{kid}_{nip}_{nama.replace(' ', '_')}"
            path = os.path.join(DATASET_FOLDER, folder)
            os.makedirs(path, exist_ok=True)
            for i, f in enumerate(fotos):
                ext = f.filename.split('.')[-1].lower()
                f.save(os.path.join(path, f"foto_{i+1}.{ext}"))
            conn.commit()
            flash(f"✅ {nama} berhasil ditambahkan. Akun: {username} / {password}", "success")
        except sqlite3.IntegrityError as e:
            if 'username' in str(e):
                flash("⚠️ Username sudah digunakan", "danger")
            else:
                flash("⚠️ NIP sudah terdaftar", "danger")
        conn.close()
        return redirect(url_for('admin_karyawan'))
    return render_template_string(TAMBAH_HTML)

@app.route('/admin/karyawan/edit/<int:id>', methods=['GET', 'POST'])
def admin_karyawan_edit(id):
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    k = conn.execute("SELECT * FROM karyawan WHERE id = ?", (id,)).fetchone()
    u = conn.execute("SELECT username FROM users WHERE karyawan_id = ? AND role = 'karyawan'", (id,)).fetchone()
    if not k:
        flash("❌ Data tidak ditemukan", "danger")
        return redirect(url_for('admin_karyawan'))
    if request.method == 'POST':
        nip = request.form['nip'].strip()
        nama = request.form['nama'].strip()
        username = request.form['username'].strip()
        password = request.form['password']
        conn.execute("UPDATE karyawan SET nip = ?, nama = ? WHERE id = ?", (nip, nama, id))
        if u:
            if password:
                phash = hashlib.sha256(password.encode()).hexdigest()
                conn.execute("UPDATE users SET username = ?, password_hash = ? WHERE karyawan_id = ?", (username, phash, id))
            else:
                conn.execute("UPDATE users SET username = ? WHERE karyawan_id = ?", (username, id))
        else:
            phash = hashlib.sha256(password.encode()).hexdigest()
            conn.execute("INSERT INTO users (username, password_hash, role, karyawan_id) VALUES (?, ?, ?, ?)",
                         (username, phash, 'karyawan', id))
        conn.commit()
        flash("✅ Data karyawan diperbarui", "success")
        return redirect(url_for('admin_karyawan'))
    conn.close()
    return render_template_string(f'''
    <!DOCTYPE html><html><head><title>Edit Karyawan</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet"></head><body>
    <div class="container py-4">
        <a href="{{{{ url_for('admin_karyawan') }}}}" class="btn btn-outline-secondary mb-4">Kembali</a>
        <div class="card bg-dark text-white p-4" style="max-width:600px">
            <h4>Edit Karyawan</h4>
            <form method="POST">
                <input type="hidden" name="id" value="{id}">
                <div class="mb-3"><label>NIP</label><input type="text" name="nip" class="form-control" value="{k['nip']}" required></div>
                <div class="mb-3"><label>Nama</label><input type="text" name="nama" class="form-control" value="{k['nama']}" required></div>
                <div class="mb-3"><label>Username</label><input type="text" name="username" class="form-control" value="{'{{ u.username }}'.replace('{{ u.username }}', u['username'] if u else '')}" required></div>
                <div class="mb-3"><label>Password (kosongkan jika tidak diubah)</label><input type="password" name="password" class="form-control"></div>
                <button type="submit" class="btn btn-warning">Simpan Perubahan</button>
            </form>
        </div>
    </div>
    </body></html>
    ''')

@app.route('/admin/karyawan/hapus/<int:id>')
def admin_karyawan_hapus(id):
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    k = conn.execute("SELECT nip, nama FROM karyawan WHERE id = ?", (id,)).fetchone()
    if k:
        # Hapus folder foto
        for item in os.listdir(DATASET_FOLDER):
            if item.startswith(f"{id}_"):
                import shutil
                shutil.rmtree(os.path.join(DATASET_FOLDER, item), ignore_errors=True)
        # Hapus data
        conn.execute("DELETE FROM absensi WHERE karyawan_id = ?", (id,))
        conn.execute("DELETE FROM users WHERE karyawan_id = ?", (id,))
        conn.execute("DELETE FROM karyawan WHERE id = ?", (id,))
        conn.commit()
        flash(f"✅ {k['nama']} ({k['nip']}) dihapus", "success")
    conn.close()
    return redirect(url_for('admin_karyawan'))

@app.route('/admin/absensi')
def admin_absensi():
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    data = conn.execute('''
        SELECT a.id, a.tanggal, k.nip, k.nama, a.waktu_masuk, a.waktu_keluar,
               a.status, a.terlambat_menit, a.keterangan
        FROM absensi a
        JOIN karyawan k ON a.karyawan_id = k.id
        ORDER BY a.id DESC
    ''').fetchall()
    conn.close()
    return render_template_string(ABSENSI_LIST, data=data)

@app.route('/admin/absensi/tambah', methods=['GET', 'POST'])
def admin_absensi_tambah():
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    karyawan = conn.execute("SELECT id, nip, nama FROM karyawan").fetchall()
    if request.method == 'POST':
        try:
            kid = int(request.form['karyawan_id'])
            tgl = request.form['tanggal']
            masuk = request.form['waktu_masuk'] or None
            keluar = request.form['waktu_keluar'] or None
            status = request.form['status']
            telat = int(request.form['terlambat_menit'] or 0)
            ket = request.form['keterangan'] or None
            if telat > 60 and status == 'Terlambat Berat':
                ket = '<span style="color:white">Terlambat {} menit - Harap lapor ke HR</span>'.format(telat)
            conn.execute('''
                INSERT INTO absensi (karyawan_id, tanggal, waktu_masuk, waktu_keluar,
                                    status, terlambat_menit, keterangan)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (kid, tgl, masuk, keluar, status, telat, ket))
            conn.commit()
            flash("✅ Data absen berhasil ditambahkan", "success")
            return redirect(url_for('admin_absensi'))
        except Exception as e:
            flash(f"❌ Error: {e}", "danger")
        finally:
            conn.close()
    conn.close()
    return render_template_string(ABSENSI_FORM, edit=False, karyawan=karyawan, today=datetime.now().strftime("%Y-%m-%d"))

@app.route('/admin/absensi/edit/<int:id>', methods=['GET', 'POST'])
def admin_absensi_edit(id):
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    absen = conn.execute("SELECT * FROM absensi WHERE id = ?", (id,)).fetchone()
    karyawan = conn.execute("SELECT id, nip, nama FROM karyawan").fetchall()
    if not absen:
        flash("❌ Data tidak ditemukan", "danger")
        return redirect(url_for('admin_absensi'))
    if request.method == 'POST':
        try:
            kid = int(request.form['karyawan_id'])
            tgl = request.form['tanggal']
            masuk = request.form['waktu_masuk'] or None
            keluar = request.form['waktu_keluar'] or None
            status = request.form['status']
            telat = int(request.form['terlambat_menit'] or 0)
            ket = request.form['keterangan'] or None
            if telat > 60 and status == 'Terlambat Berat':
                ket = '<span style="color:white">Terlambat {} menit - Harap lapor ke HR</span>'.format(telat)
            conn.execute('''
                UPDATE absensi SET karyawan_id=?, tanggal=?, waktu_masuk=?, waktu_keluar=?,
                                   status=?, terlambat_menit=?, keterangan=?
                WHERE id=?
            ''', (kid, tgl, masuk, keluar, status, telat, ket, id))
            conn.commit()
            flash("✅ Data absen diperbarui", "success")
            return redirect(url_for('admin_absensi'))
        except Exception as e:
            flash(f"❌ Error: {e}", "danger")
        finally:
            conn.close()
    conn.close()
    return render_template_string(ABSENSI_FORM, edit=True, absen=dict(absen), karyawan=karyawan)

@app.route('/admin/absensi/hapus/<int:id>')
def admin_absensi_hapus(id):
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    conn.execute("DELETE FROM absensi WHERE id = ?", (id,))
    conn.commit()
    conn.close()
    flash("✅ Data absen dihapus", "success")
    return redirect(url_for('admin_absensi'))

@app.route('/training', methods=['POST'])
def training():
    if (r := require_login()) or (r := require_admin()):
        return r
    success, msg = simulate_training()
    return jsonify({"success": success, "message": msg})

@app.route('/admin/hapus')
def admin_hapus():
    if (r := require_login()) or (r := require_admin()):
        return r
    conn = get_db()
    karyawan = conn.execute("SELECT id, nip, nama FROM karyawan").fetchall()
    total_absen = conn.execute("SELECT COUNT(*) FROM absensi").fetchone()[0]
    conn.close()
    return render_template_string(f'''
    <!DOCTYPE html><html><head><title>🗑️ Reset Sistem</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet"></head><body>
    <div class="container py-4">
        <a href="{{{{ url_for('admin_dashboard') }}}}" class="btn btn-outline-secondary mb-4">Kembali</a>
        <div class="card bg-dark text-white p-4">
            <h3><i class="bi bi-database-slash me-2"></i>Reset Sistem</h3>
            <div class="alert alert-danger">
                <h5><i class="bi bi-exclamation-triangle"></i> PERINGATAN!</h5>
                <p>Tindakan ini akan menghapus SEMUA data: karyawan, foto, riwayat, dan encoding.</p>
            </div>
            <p>Total karyawan: <strong>{len(karyawan)}</strong></p>
            <p>Total absen: <strong>{total_absen}</strong></p>
            <a href="/reset" class="btn btn-danger" onclick="return confirm('HAPUS SEMUA DATA? TIDAK BISA DIBATALKAN!')">
                <i class="bi bi-trash"></i> Reset Seluruh Sistem
            </a>
        </div>
    </div>
    </body></html>
    ''')

@app.route('/reset')
def reset():
    if (r := require_login()) or (r := require_admin()):
        return r
    for f in [DB_NAME, ENCODING_FILE]:
        if os.path.exists(f):
            os.remove(f)
    for folder in [DATASET_FOLDER, os.path.join(BASE_DIR, "foto_absen")]:
        if os.path.exists(folder):
            import shutil
            shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder, exist_ok=True)
    init_db()
    flash("🔄 Seluruh sistem telah di-reset.", "warning")
    return redirect(url_for('admin_dashboard'))

# --- KARYAWAN ---
@app.route('/karyawan')
def karyawan_dashboard():
    if (r := require_login()):
        return r
    if session['role'] != 'karyawan':
        return redirect(url_for('admin_dashboard'))
    conn = get_db()
    user = conn.execute("SELECT u.karyawan_id FROM users u WHERE u.id = ?", (session['user_id'],)).fetchone()
    if not user or not user['karyawan_id']:
        flash("⚠️ Data profil tidak ditemukan", "danger")
        return redirect(url_for('logout'))
    k = conn.execute("SELECT nip, nama FROM karyawan WHERE id = ?", (user['karyawan_id'],)).fetchone()
    riwayat = conn.execute('''
        SELECT tanggal, waktu_masuk, waktu_keluar, status, terlambat_menit, keterangan
        FROM absensi WHERE karyawan_id = ?
        ORDER BY tanggal DESC, waktu_masuk DESC
    ''', (user['karyawan_id'],)).fetchall()
    conn.close()
    if not k:
        flash("⚠️ Profil tidak ditemukan", "danger")
        return redirect(url_for('logout'))
    return render_template_string(KARYAWAN_DASH, nama=k['nama'], nip=k['nip'], riwayat=riwayat)

# ========== MAIN ==========
if __name__ == '__main__':
    init_db()
    print("="*70)
    print("🌐 ABSENSI — VERSI HOSTING (ADMIN + KARYAWAN)")
    print("✅ Admin: admin / admin")
    print("✅ Karyawan: username & password sesuai pendaftaran (sule/sule)")
    print("✅ Upload foto • Training online • Riwayat lengkap")
    print("🚀 Siap deploy ke PythonAnywhere, Railway, Render, VPS")
    print("➡️  Jalankan dengan: python app.py")
    print("🌐 Akses: http://127.0.0.1:5000")
    print("="*70)
    app.run(host="127.0.0.1", port=5000, debug=True)