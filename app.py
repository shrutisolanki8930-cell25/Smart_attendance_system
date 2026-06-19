from flask import Flask, render_template, request, redirect, send_file, jsonify
import os
import cv2
import pandas as pd
from datetime import datetime
import shutil

app = Flask(__name__)

# ---------------- HOME ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- ADD STUDENT ----------------

@app.route("/add_student", methods=["GET", "POST"])
def add_student():

    if request.method == "POST":

        student_id = request.form["student_id"]
        student_name = request.form["student_name"]
        method = request.form["method"]

        dataset_path = f"dataset/{student_id}"
        os.makedirs(dataset_path, exist_ok=True)

        # Save student details
        with open("students.txt", "a") as f:
            f.write(f"{student_id},{student_name}\n")

        # -------- IMAGE UPLOAD --------

        if method == "upload":

            images = request.files.getlist("images")

            count = 0

            for img in images:

                if img.filename == "":
                    continue

                count += 1

                img.save(
                    f"{dataset_path}/User.{student_id}.{count}.jpg"
                )

        # -------- AUTO TRAIN --------

        os.system("python train_model.py")

        return redirect("/")

    return render_template("add_student.html")


# ---------------- CAPTURE IMAGES ----------------

@app.route("/capture_images")
def capture_images():

    student_id = request.args.get("id")

    if not student_id:
        return jsonify({"message": "Student ID missing!"})

    dataset_path = f"dataset/{student_id}"
    os.makedirs(dataset_path, exist_ok=True)

    cam = cv2.VideoCapture(0)

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    count = 0

    while True:

        ret, img = cam.read()

        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:

            count += 1

            cv2.imwrite(
                f"{dataset_path}/User.{student_id}.{count}.jpg",
                gray[y:y+h, x:x+w]
            )

            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

        cv2.imshow("Capturing Faces", img)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        if count >= 30:
            break

    cam.release()
    cv2.destroyAllWindows()

    # Train Model Automatically
    os.system("python train_model.py")

    return jsonify({
        "message": "Images Captured & Model Trained!"
    })


# ---------------- START ATTENDANCE ----------------

@app.route("/start_attendance")
def start_attendance():

    os.system("python recognise.py")

    return redirect("/view_attendance")


# ---------------- VIEW ATTENDANCE ----------------

@app.route("/view_attendance")
def view_attendance():

    attendance_file = "attendance/all_attendance.csv"

    if os.path.exists(attendance_file):

        df = pd.read_csv(attendance_file)

        # Latest attendance first
        df = df.sort_values(
            by=["Date", "Time"],
            ascending=False
        )

        data = df.values.tolist()

        columns = df.columns.tolist()

        total_present = len(df)

    else:

        data = []

        columns = ["Name", "Date", "Time"]

        total_present = 0

    return render_template(
        "view_attendance.html",
        data=data,
        columns=columns,
        total_present=total_present
    )


# ---------------- DOWNLOAD ATTENDANCE ----------------

@app.route("/download_attendance")
def download_attendance():

    file = "attendance/all_attendance.csv"

    if os.path.exists(file):
        return send_file(file, as_attachment=True)

    return "No attendance available."


# ---------------- STUDENT LIST ----------------

@app.route("/students")
def students():

    students = []

    if os.path.exists("students.txt"):

        with open("students.txt") as f:

            for line in f:

                line = line.strip()

                if line == "":
                    continue

                sid, name = line.split(",")

                students.append({
                    "id": sid,
                    "name": name
                })

    return render_template(
        "students.html",
        students=students
    )


# ---------------- DELETE STUDENT ----------------

@app.route("/delete_student/<student_id>")
def delete_student(student_id):

    folder = f"dataset/{student_id}"

    try:

        # ---------------- GET STUDENT NAME ----------------

        student_name = None

        if os.path.exists("students.txt"):

            with open("students.txt", "r") as f:

                lines = f.readlines()

            for line in lines:

                line = line.strip()

                if line == "":
                    continue

                sid, name = line.split(",")

                if sid.strip() == student_id.strip():

                    student_name = name.strip()

                    break

        # ---------------- DELETE DATASET ----------------

        if os.path.exists(folder):

            shutil.rmtree(folder, ignore_errors=True)

        # ---------------- REMOVE FROM students.txt ----------------

        if os.path.exists("students.txt"):

            with open("students.txt", "r") as f:
                lines = f.readlines()

            with open("students.txt", "w") as f:

                for line in lines:

                    if not line.startswith(student_id + ","):
                        f.write(line)

        # ---------------- DELETE ATTENDANCE ----------------

        attendance_file = "attendance/all_attendance.csv"

        if os.path.exists(attendance_file):

            df = pd.read_csv(attendance_file)

            if student_name:

                # Remove spaces issue
                df["Name"] = df["Name"].astype(str).str.strip()

                # Delete matching student rows
                df = df[df["Name"] != student_name]

                # Save updated file
                df.to_csv(attendance_file, index=False)

        # ---------------- RETRAIN MODEL ----------------

        os.system("python train_model.py")

        return redirect("/students")

    except Exception as e:

        return f"Error deleting student: {str(e)}"

# ---------------- RUN APP ----------------

if __name__ == "__main__":
    app.run(debug=False)