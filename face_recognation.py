import cv2
import numpy as np
import face_recognition
import os
import random
from datetime import datetime
from fer import FER
from tensorflow.keras.models import load_model
mask_model = load_model("mask_detector.model")

emotion_detector = FER(mtcnn=True)

# Dosya yolları
path = 'Images'
emoji_path = 'Emojis'

# Referans görselleri yükleniyor
images = []
classNames = []
myList = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
for cls in myList:
    curImg = cv2.imread(f'{path}/{cls}')
    images.append(curImg)
    classNames.append(os.path.splitext(cls)[0])
print(f"Yüklü sınıflar: {classNames}")

# Emoji görselleri yükleniyor
emojis = {}
emoji_files = [f for f in os.listdir(emoji_path) if f.lower().endswith('.png')]
for emoji_file in emoji_files:
    emotion = os.path.splitext(emoji_file)[0].lower()
    emoji_img = cv2.imread(f'{emoji_path}/{emoji_file}', cv2.IMREAD_UNCHANGED)
    emojis[emotion] = emoji_img

emotion_map = {
    'angry': 'angry',
    'fear': 'fear',
    'happy': 'happy',
    'sad': 'sad',
    'surprise': 'surprise',
    'neutral': 'neutral'
}

# Emoji hareketi için yapı
active_emojis = []

def spawn_emojis(emotion_key, frame_shape, count=3):
    for _ in range(count):
        size = random.randint(40, 80)
        x = random.randint(0, frame_shape[1] - size)
        y = random.randint(0, frame_shape[0] - size)
        vx = random.randint(-3, 3)
        vy = random.randint(-3, 3)
        if vx == 0 and vy == 0:
            vx = 2
        lifetime = random.randint(30, 100)
        active_emojis.append({
            'emoji': emotion_key,
            'pos': [x, y],
            'vel': [vx, vy],
            'size': size,
            'lifetime': lifetime,
            'alpha': 1.0
        })

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            encode = face_recognition.face_encodings(img)[0]
            encodeList.append(encode)
        except IndexError:
            print("Face not found in one of the images. Skipping...")
    return encodeList

def markAttendance(name):
    with open('attendance.csv', 'a+') as f:
        f.seek(0)
        myDataList = f.readlines()
        nameList = [line.split(',')[0] for line in myDataList]
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.write(f'\n{name},{dtString}')

def overlay_emoji(frame, emoji_img, x, y, size=50):
    emoji_resized = cv2.resize(emoji_img, (size, size))
    if emoji_resized.shape[2] == 4:
        alpha = emoji_resized[:, :, 3] / 255.0
        emoji_rgb = emoji_resized[:, :, :3]
        roi_y1 = max(0, y)
        roi_y2 = min(frame.shape[0], y + size)
        roi_x1 = max(0, x)
        roi_x2 = min(frame.shape[1], x + size)
        emoji_y1 = 0 if y >= 0 else -y
        emoji_y2 = size if y + size <= frame.shape[0] else frame.shape[0] - y
        emoji_x1 = 0 if x >= 0 else -x
        emoji_x2 = size if x + size <= frame.shape[1] else frame.shape[1] - x
        if roi_y2 > roi_y1 and roi_x2 > roi_x1:
            roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            for c in range(3):
                roi[:, :, c] = roi[:, :, c] * (1 - alpha[emoji_y1:emoji_y2, emoji_x1:emoji_x2]) + \
                               emoji_rgb[emoji_y1:emoji_y2, emoji_x1:emoji_x2, c] * alpha[emoji_y1:emoji_y2, emoji_x1:emoji_x2]
            frame[roi_y1:roi_y2, roi_x1:roi_x2] = roi
    else:
        frame[y:y+size, x:x+size] = emoji_resized
    return frame

# attendance.csv yoksa oluştur
if not os.path.exists('attendance.csv'):
    with open('attendance.csv', 'w') as f:
        f.write('Name,Time')

print("Encoding faces...")
encodeListKnown = findEncodings(images)
print(f"Encoding Complete. {len(encodeListKnown)} faces encoded.")

# Kamera başlat
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        name = "Unknown"
        if len(faceDis) > 0:
            matchIndex = np.argmin(faceDis)
            if matches[matchIndex]:
                name = classNames[matchIndex].upper()

        y1, x2, y2, x1 = [val * 4 for val in faceLoc]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)

        if name != "Unknown":
            markAttendance(name)

        face_img = img[y1:y2, x1:x2]

        # Maske tespiti düzeltildi
        try:
            resized_face = cv2.resize(face_img, (224, 224))
            face_array = np.expand_dims(resized_face / 255.0, axis=0)
            mask_result = mask_model.predict(face_array)
            print("Mask model raw output:", mask_result[0])

            labels = ["Mask", "No Mask"]
            predicted_label = np.argmax(mask_result[0])
            mask_label = labels[predicted_label]
            mask_color = (0, 255, 0) if mask_label == "Mask" else (0, 0, 255)
            cv2.putText(img, mask_label, (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mask_color, 2)
        except Exception as e:
            print(f"Mask detection error: {e}")

        # Duygu tespiti
        try:
            emotions = emotion_detector.detect_emotions(face_img)
            if emotions:
                emotion = emotions[0]['emotions']
                dominant_emotion = max(emotion.items(), key=lambda x: x[1])[0]
                emotion_score = max(emotion.values())
                emotion_text = f"{dominant_emotion}: {emotion_score:.2f}"
                cv2.putText(img, emotion_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                emoji_key = emotion_map.get(dominant_emotion.lower(), 'neutral')
                spawn_emojis(emoji_key, img.shape, count=3)
        except Exception as e:
            print(f"Emotion detection error: {e}")

    # Hareketli emojiler
    for emoji in active_emojis[:]:
        x, y = emoji['pos']
        vx, vy = emoji['vel']
        size = emoji['size']
        emoji_img = emojis.get(emoji['emoji'], None)
        if emoji_img is not None:
            x += vx
            y += vy
            if x < 0 or x > img.shape[1] - size:
                vx = -vx
            if y < 0 or y > img.shape[0] - size:
                vy = -vy
            emoji['pos'] = [x, y]
            emoji['vel'] = [vx, vy]
            emoji['lifetime'] -= 1
            alpha = max(0, emoji['lifetime'] / 100.0)
            emoji['alpha'] = alpha
            emoji_display = emoji_img.copy()
            if emoji_display.shape[2] == 4:
                emoji_display[:, :, 3] = (emoji_display[:, :, 3] * alpha).astype(np.uint8)
            img = overlay_emoji(img, emoji_display, int(x), int(y), size=size)
        if emoji['lifetime'] <= 0:
            active_emojis.remove(emoji)

    cv2.imshow('Face Recognition with Emojis', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
