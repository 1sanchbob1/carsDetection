import cv2



#RGB to grey

bg_subtractor = cv2.createBackgroundSubtractorMOG2()


cap = cv2.VideoCapture("cars.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    fg_mask = bg_subtractor.apply(frame)

    
    _, motion_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)

    cv2.imshow("Original", frame)
    cv2.imshow("Motion Only", motion_mask)

    if cv2.waitKey(30) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()





# Catching cars with green triangles

cap = cv2.VideoCapture("cars.mp4")

object_detector = cv2.createBackgroundSubtractorMOG2(
    history=100,
    varThreshold=40,
    detectShadows=False
)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    mask = object_detector.apply(frame)

    _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 400:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          (0, 255, 0), 2)

    cv2.imshow("Cars Detection", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()




