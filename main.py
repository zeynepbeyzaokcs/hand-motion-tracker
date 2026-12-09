import cv2

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    
    if not success:
        print("Kameradan görüntü alınamadı.")
        break


    frame = cv2.flip(frame, 1)


    cv2.imshow("Hand Motion Tracker", frame)

   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()