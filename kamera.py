import cv2
import time

def cek_kamera_tersedia(max_test=10):
    """
    Mencoba membuka kamera dari indeks 0 sampai max_test
    Menampilkan kamera mana saja yang berhasil dibuka beserta resolusi nya
    """
    print("=== SEDANG MEMERIKSA KAMERA YANG TERSEDIA ===\n")
    kamera_tersedia = []

    for i in range(max_test):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)   # CAP_DSHOW lebih stabil di Windows
        # Jika pakai Linux/Mac, gunakan: cv2.VideoCapture(i)

        if cap.isOpened():
            # Coba baca satu frame untuk memastikan benar-benar berfungsi
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                print(f"√ Kamera {i} TERDETEKSI  →  Resolusi: {w}x{h}")
                kamera_tersedia.append(i)

                # Tampilkan preview kecil selama 2 detik (bisa dilewati dengan tekan 'q')
                cv2.imshow(f'Kamera {i} ({w}x{h})', frame)
                print(f"   Preview ditampilkan... tekan 'q' untuk lanjut ke kamera berikutnya")
            else:
                print(f"× Kamera {i} terbuka tapi tidak bisa baca frame")
            
            cap.release()

            # Tunggu sebentar atau tekan tombol
            while True:
                key = cv2.waitKey(50) & 0xFF
                if key == ord('q') or key == ord(' '):
                    break

            cv2.destroyAllWindows()
        else:
            print(f"- Kamera {i} TIDAK TERDETEKSI")

        time.sleep(0.3)  # jeda kecil antar pengetesan

    cv2.destroyAllWindows()

    print("\n" + "="*50)
    if kamera_tersedia:
        print(f"Kamera yang berhasil ditemukan: {kamera_tersedia}")
        print(f"Gunakan salah satu angka ini di variabel 'kamera =' pada program absensi")
        print("   Contoh: kamera = 0   atau   kamera = 1")
    else:
        print("Tidak ada kamera yang terdeteksi.")
        print("   • Pastikan webcam sudah terpasang dan driver terinstall")
        print("   • Coba cabut-pasang kembali kabel USB")
        print("   • Di Windows, coba jalankan sebagai Administrator")

    print("="*50)

if __name__ == "__main__":
    # Ubah angka 10 jika kamu punya lebih dari 10 kamera (jarang sekali)
    cek_kamera_tersedia(max_test=10)