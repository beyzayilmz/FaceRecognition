import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Görsel klasörü
path = "Images"
images = []
classNames = []
myList = os.listdir(path)

# Görselleri yükle
for cl in myList:
    img = cv2.imread(f'{path}/{cl}')
    if img is None:
        print(f"❌ HATA: {cl} yüklenemedi.")
        continue
    images.append(img)
    classNames.append(os.path.splitext(cl)[0])

# Encoding fonksiyonu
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

# Yoklama kaydı
def markAttendence(name):
    if not os.path.exists('Attendence.csv'):
        with open('Attendence.csv', 'w') as f:
            f.write('Name,Time\n')

    with open('Attendence.csv', 'r+') as f:
        myDataList = f.readlines()
        nameList = [line.split(',')[0] for line in myDataList if line.strip()]
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')

# Encode işlemi
encodeListKnown = findEncodings(images)
print('✅ Encoding Complete')

# Kamera başlat
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        print("❌ Kamera görüntüsü alınamadı.")
        break

    # Küçült ve RGB yap
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    # Yüz tespiti ve encoding
    facesCurFrame = face_recognition.face_locations(imgS)
    encodeCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodeCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            print(name)

            # Orijinal boyuta döndür
            y1, x2, y2, x1 = [val * 4 for val in faceLoc]

            # Kutuyu çiz ve ismi yaz
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

            # Yoklama kaydı
            markAttendence(name)

    # Kamerayı göster
    cv2.imshow('Webcam', img)

    # Çıkmak için q tuşuna bas
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
