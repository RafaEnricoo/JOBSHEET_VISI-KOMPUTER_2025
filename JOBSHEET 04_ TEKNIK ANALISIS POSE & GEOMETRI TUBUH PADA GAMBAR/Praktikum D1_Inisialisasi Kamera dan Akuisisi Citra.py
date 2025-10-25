import cv2, time

# Inisialisasi kamera (index 0 untuk webcam utama)
cap = cv2.VideoCapture(0)

# Periksa apakah kamera berhasil dibuka
if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka. Coba index 1/2.")

frames, t0 = 0, time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frames += 1

    # Hitung FPS (frame per second)
    if time.time() - t0 >= 1.0:
        cv2.setWindowTitle("Preview", f"Preview (FPS ~ {frames})")
        frames, t0 = 0, time.time()

    # Tampilkan hasil tangkapan kamera
    cv2.imshow("Preview", frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Lepaskan kamera dan tutup jendela
cap.release()
cv2.destroyAllWindows()
