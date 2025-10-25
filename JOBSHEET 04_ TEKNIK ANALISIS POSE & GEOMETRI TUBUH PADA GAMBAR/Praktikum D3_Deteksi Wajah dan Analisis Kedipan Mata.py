import cv2
import numpy as np
from cvzone.FaceMeshModule import FaceMeshDetector

# Indeks mata kiri (berdasarkan model MediaPipe FaceMesh)
# Vertikal: 159 (atas), 145 (bawah)
# Horizontal: 33 (kiri), 133 (kanan)
L_TOP, L_BOTTOM, L_LEFT, L_RIGHT = 159, 145, 33, 133

# Fungsi jarak Euclidean
def dist(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# Inisialisasi kamera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka.")

# Inisialisasi detektor FaceMesh
# staticMode=False → deteksi tiap frame
# maxFaces=2 → bisa mendeteksi 2 wajah
# minDetectionCon & minTrackCon → ambang kepercayaan
detector = FaceMeshDetector(staticMode=False, maxFaces=2,
                            minDetectionCon=0.5, minTrackCon=0.5)

# Variabel untuk menghitung kedipan
blink_count = 0
closed_frames = 0
CLOSED_FRAMES_THRESHOLD = 3   # jumlah frame berturut-turut untuk dianggap kedipan
EYE_AR_THRESHOLD = 0.20       # ambang EAR untuk menilai mata tertutup
is_closed = False

while True:
    ok, img = cap.read()
    if not ok:
        break

    # Deteksi wajah dan landmark
    img, faces = detector.findFaceMesh(img, draw=True)

    if faces:
        face = faces[0]  # landmark wajah pertama (468 titik koordinat)

        # Hitung Eye Aspect Ratio (EAR) sederhana untuk mata kiri
        v = dist(face[L_TOP], face[L_BOTTOM])     # jarak vertikal
        h = dist(face[L_LEFT], face[L_RIGHT])     # jarak horizontal
        ear = v / (h + 1e-8)                      # hindari pembagian nol

        # Tampilkan EAR di layar
        cv2.putText(img, f"EAR(L): {ear:.3f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # Logika mendeteksi kedipan
        if ear < EYE_AR_THRESHOLD:
            closed_frames += 1
            if closed_frames >= CLOSED_FRAMES_THRESHOLD and not is_closed:
                blink_count += 1
                is_closed = True
        else:
            closed_frames = 0
            is_closed = False

        # Tampilkan jumlah kedipan
        cv2.putText(img, f"Blink: {blink_count}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Tampilkan frame
    cv2.imshow("FaceMesh + EAR", img)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
