import cv2
from cvzone.HandTrackingModule import HandDetector

# Inisialisasi kamera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka.")

# Inisialisasi detektor tangan
# staticMode=False → deteksi tiap frame
# maxHands=1 → hanya mendeteksi satu tangan
# modelComplexity=1 → tingkat kompleksitas model deteksi
# detectionCon, minTrackCon → ambang batas deteksi & pelacakan
detector = HandDetector(staticMode=False, maxHands=1,
                        modelComplexity=1,
                        detectionCon=0.5, minTrackCon=0.5)

while True:
    ok, img = cap.read()
    if not ok:
        break

    # Deteksi tangan
    hands, img = detector.findHands(img, draw=True, flipType=True)
    # flipType=True agar tampilan cermin (mirror) — sesuai arah gerakan tangan di layar

    if hands:
        hand = hands[0]  # Mengambil data tangan pertama
        # Mendapatkan status setiap jari (1 = terbuka, 0 = tertutup)
        fingers = detector.fingersUp(hand)

        # Menghitung total jari yang terangkat
        count = sum(fingers)

        # Tampilkan hasil di layar
        cv2.putText(img, f"Fingers: {count} {fingers}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Tampilkan frame hasil deteksi
    cv2.imshow("Hands + Fingers", img)

    # Tekan 'q' untuk keluar dari loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Lepaskan kamera dan tutup jendela
cap.release()
cv2.destroyAllWindows()
