import cv2
import os
import numpy as np
from PIL import Image

dataset_path = "dataset"

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

faces = []
ids = []

for person_id in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_id)

    if not os.path.isdir(person_folder):
        continue

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        if not image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        gray_img = Image.open(image_path).convert('L')
        img_numpy = np.array(gray_img, 'uint8')

        detected_faces = face_detector.detectMultiScale(img_numpy)

        for (x, y, w, h) in detected_faces:
            faces.append(img_numpy[y:y+h, x:x+w])
            ids.append(int(person_id))

if len(faces) == 0:
    print("No faces found in dataset!")
    exit()

recognizer.train(faces, np.array(ids))

if not os.path.exists("trainer"):
    os.makedirs("trainer")

recognizer.save("trainer/trainer.yml")

print("Model trained successfully!")