import cv2
import mediapipe as mp

# Initialize Mediapipe Hand model
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Start camera
cap = cv2.VideoCapture(0)

# Tip landmarks index for each finger
finger_tips = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Mirror image
    h, w, c = img.shape
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_img)

    finger_count = 0

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            lm_list = []
            for id, lm in enumerate(handLms.landmark):
                lm_list.append((id, int(lm.x * w), int(lm.y * h)))

            # Thumb
            if lm_list[finger_tips[0]][1] > lm_list[finger_tips[0] - 1][1]:
                finger_count += 1

            # Other 4 fingers
            for tip in finger_tips[1:]:
                if lm_list[tip][2] < lm_list[tip - 2][2]:
                    finger_count += 1

    # Display count
    cv2.putText(img, f"Fingers: {finger_count}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow("Finger Counter", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
