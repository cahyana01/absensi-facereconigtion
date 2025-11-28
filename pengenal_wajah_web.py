import numpy as np
import face_recognition
import cv2
import os
import time
import requests

# Coba impor pustaka face_recognition, instal jika belum ada
try:
    import face_recognition
    from tqdm import tqdm
    import pickle
    import cv2
    from ultralytics import YOLO
    import numpy as np
except ImportError:
    print("Library tidak ditemukan, menginstal sekarang...")
    os.system(
        "pip install numpy==1.24.3 face_recognition==1.3.0 tqdm==4.67.0 pickle-mixin==1.0.2 opencv-python==4.10.0.84 ultralytics==8.3.32 requests==2.32.3 pyserial==3.5 keyboard==0.13.5")

    from tqdm import tqdm
    import pickle
    import cv2
    from ultralytics import YOLO
    import numpy as np
    import face_recognition  # Coba impor kembali setelah instalasi


# Inisialisasi timer
timer_start = None
timer_duration = 5  # Timer countdown dalam detik
sekali_kirim = 0
elapsed_time = 0
remaining_time = 0

#######################################################################
folder_wajah = "dataset_wajah"
model_yolo = "model_yolov8.pt"
kamera = 0
toleransi = 0.5  # semakin kecil semakin detail perbedaan wajah, tapi sensitifitas berkurang
timer = 5  # absensi dimulai setelah wajah terdeteksi selama 5 detik


########################################################################
# jangan diubah, jgn dihapus
url = "https://localhost.scode.web.id/2025-rezky-absensi-facereconigtion/absen.php"
url_absen = "https://localhost.scode.web.id/2025-rezky-absensi-facereconigtion/cek_absen.php?id_karyawan="

data_dataset = []
data_semua = {}
data_nama = []
status_nama = []
konfirmasi_nama = []
# Load YOLO model
yolo_model = YOLO(model_yolo)
# Open the camera
cam = cv2.VideoCapture(kamera)
timer1 = 0
timer2 = 0

nama = ""
id = ""


# Check if the camera is opened successfully

if not cam.isOpened():
    while (1):
        print("Error: Could not open camera.")
        print("Periksa nomor kamera / sambungan kamera ... ")
        time.sleep(1)
else:
    print("Camera opened successfully.")
    response = requests.get(url_absen)


def web(message):
    global url_absen
    response = requests.get(url_absen+message)

    print(response)
    time.sleep(2)


def hapus_semua_dalam_folder(folder_path):
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        try:
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.remove(item_path)  # Hapus file atau symlink
            elif os.path.isdir(item_path):
                hapus_semua_dalam_folder(item_path)  # Hapus isi subfolder dulu
                os.rmdir(item_path)  # Hapus subfolder setelah kosong
        except Exception as e:
            print(f"Gagal menghapus {item_path}: {e}")


def image_manager():
    global url, data_dataset, folder_wajah

    hapus_semua_dalam_folder(folder_wajah)

    # Membaca data dataset yang ada
    if not os.path.exists(folder_wajah):
        os.mkdir(folder_wajah)
    for k in os.listdir(folder_wajah):
        for l in os.listdir(os.path.join(folder_wajah, k)):
            data_dataset.append(l)

    print(data_dataset)

    # Ambil data karyawan dari server
    respon = requests.get(url=url)
    print(respon.text)

    # Proses setiap karyawan
    for karyawan in eval(respon.text):
        id = karyawan["id_karyawan"]
        nama = karyawan["nama"]

        # Buat folder jika belum ada
        nama_folder = os.path.join(folder_wajah, id + "_" + nama)
        if not os.path.isdir(nama_folder):
            os.mkdir(nama_folder)
            print("Membuat folder ", nama_folder)

        # Download dan cek gambar karyawan
        for i in range(10):
            url_gambar = karyawan["out_" + str(i + 1)]
            url_gambar = url_gambar.replace("\\", "").replace("////", "//")

            # Unduh gambar
            gambar_respon = requests.get(url_gambar)
            if gambar_respon.status_code == 200:
                path_gambar_lokal = os.path.join(
                    nama_folder, nama + "_" + str(i + 1) + ".jpg")

                # Cek jika file sudah ada di lokal
                if os.path.exists(path_gambar_lokal):
                    # Ukuran file dari web (dalam KB)
                    ukuran_web = len(gambar_respon.content) / 1024

                    # Ukuran file lokal (dalam KB)
                    ukuran_lokal = os.path.getsize(path_gambar_lokal) / 1024

                    # Bandingkan ukuran file dengan toleransi kecil (misalnya 0.1 KB)
                    if abs(ukuran_web - ukuran_lokal) > 0.1:

                        print(
                            f"Perubahan ukuran terdeteksi pada gambar: {path_gambar_lokal}")
                        print(
                            f"Ukuran web: {ukuran_web:.2f} KB, Ukuran lokal: {ukuran_lokal:.2f} KB")

                # Simpan gambar dari web
                with open(path_gambar_lokal, "wb") as data:
                    data.write(gambar_respon.content)
            else:
                print(f"Gagal mengunduh gambar dari {url_gambar}")


def encoding_wajah():
    global data_nama, data_semua, folder_wajah
    print("Mulai proses Encoding ( perlu waktu tergantung jumlah foto )")

    for nama in os.listdir(folder_wajah):
        poto = []  # List untuk menyimpan encoding wajah
        sub_folder = os.path.join(folder_wajah, nama)

        # Pastikan sub_folder benar-benar folder
        if os.path.isdir(sub_folder):
            for b in tqdm(os.listdir(sub_folder)):
                path_image = os.path.join(sub_folder, b)

                # Pastikan file adalah gambar
                if os.path.isfile(path_image):
                    # Baca gambar
                    frame = cv2.imread(path_image)
                    # # Save the image as a PNG file
                    # frame = cv2.resize(frame, (640, 640),
                    #                    interpolation=cv2.INTER_AREA)
                    cv2.imwrite('dummy.png', frame)
                    frame = cv2.imread('dummy.png')

                    # Adjust contrast and brightness
                    alpha = 2.5  # Contrast control
                    beta = 20    # Brightness control
                    frame = cv2.convertScaleAbs(
                        frame, alpha=alpha, beta=beta)

                    input_face_locations = face_recognition.face_locations(
                        frame)

                    # Dapatkan encoding wajah menggunakan face_recognition
                    face_encodings = face_recognition.face_encodings(
                        frame, input_face_locations)

                    # Pastikan encoding berhasil
                    if face_encodings:
                        poto.append(face_encodings[0])

        # Tambahkan encoding ke data_semua jika ada
        if poto:
            data_semua[nama] = poto
            print(f"{nama} selesai.")

    # Simpan encoding ke file .bin
    with open("encoding_wajah.bin", "wb") as f:
        pickle.dump(data_semua, f)
    print("Data encoding disimpan dalam file encoding_wajah.bin")


def inisiasi():
    global data_semua, data_nama, folder_wajah

    print(" >>>>>  Jika ada perubahan pada folder nama / foto, wajib menghapus file encoding_wajah.bin <<<<<  ")
    time.sleep(3)
    image_manager()

    try:
        with open("encoding_wajah.bin", "rb") as f:
            print("Memuat data encoding sebelumnya .. ")
            data_semua = pickle.load(f)
            f.close()
    except:
        print("Gagal memuat data encoding sebelumnya, membuat file baru ...")
        encoding_wajah()

    data_nama = list(data_semua.keys())
    print("Data nama : ", data_nama)

    if data_nama != os.listdir(folder_wajah):
        print("perubahan data terdeteksi, membuat encoding baru ... ")
        os.remove("encoding_wajah.bin")
        data_nama = []
        data_semua = {}
        encoding_wajah()
        with open("encoding_wajah.bin", "rb") as f:
            print("Memuat data encoding sebelumnya .. ")
            data_semua = pickle.load(f)
            f.close()

        data_nama = list(data_semua.keys())
        print("Data nama : ", data_nama)

    for l in (data_nama):
        status_nama.append(0)
        konfirmasi_nama.append(0)


def deteksi():
    global timer_start, elapsed_time, sekali_kirim, last_detected_name, timer_duration, nama, id, data_nama

    # Inisialisasi variabel
    timer_start = None
    elapsed_time = 0
    sekali_kirim = False
    last_detected_name = None

    while True:
        # Baca frame dari kamera
        res, frame = cam.read()
        nama_terdeteksi = None

        # Periksa apakah frame berhasil dibaca
        if not res:
            print("Error: Could not read frame.")
            break

        # Jalankan YOLO untuk deteksi
        results = yolo_model(frame)

        # Loop setiap hasil deteksi
        if len(results) == 1:
            nama_terdeteksi = "Tidak Dikenali"
            nama = nama_terdeteksi
            id = ""
            for r in results:
                boxes = r.boxes.xyxy.tolist()
                for box in boxes:
                    # Ekstraksi koordinat bounding box
                    x1, y1, x2, y2 = map(int, box[:4])

                    # Potong dan proses gambar untuk pengenalan wajah
                    if y1 >= 20:
                        image_rgb = frame[y1-20:y2, x1:x2]
                        cv2.rectangle(frame, (x1, y1-20),
                                      (x2, y2), (0, 255, 0), 2)
                    else:
                        image_rgb = frame[y1:y2, x1:x2]
                        cv2.rectangle(frame, (x1, y1),
                                      (x2, y2), (0, 255, 0), 2)

                    # Penyesuaian kontras dan kecerahan
                    alpha = 2.5
                    beta = 20
                    image_rgb = cv2.convertScaleAbs(
                        image_rgb, alpha=alpha, beta=beta)

                    input_face_encodings = face_recognition.face_encodings(
                        image_rgb)

                    koordinat = 0
                    # Cek kecocokan dengan data wajah yang dikenal
                    for k in data_nama:
                        konfirmasi_nama[data_nama.index(k)] = 0
                        for l in data_semua[k]:
                            matches = face_recognition.compare_faces(
                                [l], input_face_encodings[0], tolerance=toleransi) if input_face_encodings else []
                            if True in matches:
                                konfirmasi_nama[data_nama.index(k)] += 1

                        koordinat += 10

                        probabilitas = (
                            konfirmasi_nama[data_nama.index(k)] / len(data_semua[k]) * 100)
                        print("Probabilitas : ", k,
                              probabilitas, "%")
                        # Tampilkan nama di frame
                        cv2.putText(frame, k.split("_")[1] + " " +
                                    str(round(probabilitas, 1)) +
                                    "%", (0, 60 + koordinat*2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

                        if (konfirmasi_nama[np.argmax(konfirmasi_nama)] != 0):
                            nama_terdeteksi = data_nama[np.argmax(
                                konfirmasi_nama)]

                        try:
                            nama = nama_terdeteksi.split("_")[1]
                            id = nama_terdeteksi.split("_")[0]
                        except:
                            pass

                    # Tampilkan nama di frame
                    cv2.putText(frame, nama, (x1, y1 - 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    cv2.putText(frame, id, (x1, y1 - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Logika Timer
        if nama_terdeteksi != "Tidak Dikenali":
            if nama_terdeteksi != last_detected_name:
                # Nama baru terdeteksi, reset timer
                timer_start = time.time()
                sekali_kirim = False
                last_detected_name = nama_terdeteksi

            elapsed_time = time.time() - timer_start
            remaining_time = timer_duration - elapsed_time
            if remaining_time < 0:
                remaining_time = 0

            if remaining_time <= 0 and not sekali_kirim:

                print("....................... MENGIRIM ABSEN ........................")
                sekali_kirim = True
                cv2.putText(frame, "MENGIRIM ABSEN ...", (0, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                web(id)

        else:
            # Reset jika tidak ada nama yang terdeteksi
            timer_start = None
            elapsed_time = 0
            sekali_kirim = False
            last_detected_name = None

        # Tampilkan timer di frame
        if timer_start:
            cv2.putText(frame, f"Status : ({round(remaining_time, 1)}s)", (0, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # Tampilkan frame
        cv2.imshow('YOLO Detection', frame)

        # Tombol keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Bersihkan sumber daya
    cam.release()
    cv2.destroyAllWindows()


inisiasi()
deteksi()
