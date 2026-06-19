import cv2
import os

cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

student_id = input("Enter Student ID: ")

if not os.path.exists("dataset"):
    os.makedirs("dataset")

count = 0

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        folder = f"dataset/{student_id}"
os.makedirs(folder, exist_ok=True)

cv2.imwrite(f"{folder}/User.{student_id}.{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow('Dataset Collection', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    elif count >= 80:
        break

cam.release()
cv2.destroyAllWindows()

print("Dataset collection complete!")