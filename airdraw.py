import cv2
import mediapipe as mp
import numpy as np

# Inisialisasi Mediapipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Warna-warna
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0),
          (0, 255, 255), (255, 0, 255), (255, 255, 255)]
color_names = ["Red", "Green", "Blue", "Yellow", "Magenta", "White"]
current_color = colors[0]

# Canvas untuk menggambar
canvas = np.zeros((480, 640, 3), np.uint8)
prev_x, prev_y = 0, 0

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)  # Mirror view
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Area pilihan warna (lingkaran di atas)
    for i, color in enumerate(colors):
        cv2.circle(frame, (60 + i*90, 50), 25, color, -1)
        cv2.putText(frame, color_names[i], (40 + i*90, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Active Color: {color_names[colors.index(current_color)]}",
                (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, current_color, 2)

    # Proses deteksi tangan
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = frame.shape
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            if lm_list:
                # Titik ujung jari telunjuk (index finger tip = id 8)
                x1, y1 = lm_list[8]

                # Jika jari berada di area palet warna
                if y1 < 100:
                    for i in range(len(colors)):
                        if 60 + i*90 - 25 < x1 < 60 + i*90 + 25:
                            current_color = colors[i]
                else:
                    # Menggambar di canvas
                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = x1, y1
                    cv2.line(canvas, (prev_x, prev_y), (x1, y1), current_color, 5)
                    prev_x, prev_y = x1, y1
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        prev_x, prev_y = 0, 0

    # Gabungkan frame kamera dengan kanvas
    combined = np.hstack((frame, canvas))

    cv2.imshow("Air Draw - OpenCV Hand Tracking", combined)

    key = cv2.waitKey(10)
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros((480, 640, 3), np.uint8)  # Hapus gambar

cap.release()
cv2.destroyAllWindows()
