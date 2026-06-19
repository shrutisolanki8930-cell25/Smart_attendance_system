import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os
import time

# ---------------- LOAD TRAINED MODEL ----------------

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read("trainer/trainer.yml")

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)

font = cv2.FONT_HERSHEY_SIMPLEX

# ---------------- LOAD STUDENT NAMES ----------------

names = {}

if os.path.exists("students.txt"):

    with open("students.txt") as f:

        for line in f:

            line = line.strip()

            if line == "":
                continue

            sid, name = line.split(",")

            names[int(sid)] = name

# ---------------- ATTENDANCE SETUP ----------------

if not os.path.exists("attendance"):
    os.makedirs("attendance")

attendance_file = "attendance/all_attendance.csv"

# Create file if not exists

if not os.path.exists(attendance_file):

    df = pd.DataFrame(
        columns=["Name", "Date", "Time"]
    )

    df.to_csv(attendance_file, index=False)

# Prevent duplicate marking during same session

marked_today = set()

print("Starting Attendance...")

start_time = time.time()

duration = 10

while True:

    ret, img = cam.read()

    if not ret:
        print("Failed to access camera")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        1.2,
        5
    )

    for (x, y, w, h) in faces:

        student_id, confidence = recognizer.predict(
            gray[y:y+h, x:x+w]
        )

        if confidence < 50 and student_id in names:

            name = names[student_id]

            now = datetime.now()

            today_date = now.strftime("%Y-%m-%d")

            current_time = now.strftime("%H:%M:%S")

            if name not in marked_today:

                df = pd.read_csv(attendance_file)

                already_marked = (
                    (df["Name"] == name) &
                    (df["Date"] == today_date)
                ).any()

                if not already_marked:

                    new_entry = pd.DataFrame(
                        [[name, today_date, current_time]],
                        columns=["Name", "Date", "Time"]
                    )

                    df = pd.concat(
                        [df, new_entry],
                        ignore_index=True
                    )

                    df.to_csv(
                        attendance_file,
                        index=False
                    )

                    print(f"{name} marked present!")

                marked_today.add(name)

        else:

            name = "Unknown"

        # Draw rectangle

        cv2.rectangle(
            img,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            str(name),
            (x+5, y-5),
            font,
            1,
            (255, 255, 255),
            2
        )

    cv2.imshow("Attendance System", img)

    # Press Q to exit

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # Auto close

    if time.time() - start_time > duration:
        break

cam.release()

cv2.destroyAllWindows()

print("Attendance session completed.")