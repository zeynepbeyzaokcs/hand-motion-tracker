import cv2
from hand_detector import HandDetector

cap = cv2.VideoCapture(0)
detector = HandDetector(max_hands=1, detection_con=0.7)

while True:
    success, frame = cap.read()
    
    if not success:
        print("Kameradan görüntü alınamadı.")
        break


    frame = cv2.flip(frame, 1)

    frame = detector.find_hands(frame, draw=True)

    lm_list = detector.find_positions(frame)

    #Test: El algılandığında işaret parmağının ucunu (id=8) vurgula
    if len(lm_list) != 0:
        x8, y8 = lm_list[8][1], lm_list[8][2]
        cv2.circle(frame, (x8, y8), 10, (255, 0, 255), cv2.FILLED)


    cv2.imshow("Hand Motion Tracker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

    if cv2.getWindowProperty("Hand Motion Tracker", cv2.WND_PROP_VISIBLE) < 1:
        break
   

cap.release()
cv2.destroyAllWindows()