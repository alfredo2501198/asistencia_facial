import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
from datetime import datetime

# =========================
# Cargar imágenes conocidas
# =========================

path = 'dataset'
images = []
classNames = []

myList = os.listdir(path)
print(myList)

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])

print(classNames)

# =========================
# Codificar rostros
# =========================

def findEncodings(images, names):
    encodeList = []
    validNames = []

    for img, name in zip(images, names):
        if img is None:
            print(f'No se pudo leer la imagen: {name}')
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)

        if len(encodes) == 0:
            print(f'No se detecto rostro en: {name}')
            continue

        encodeList.append(encodes[0])
        validNames.append(name)

    return encodeList, validNames


def initCamera(indexes=(0, 1, 2)):
    for idx in indexes:
        cap = cv2.VideoCapture(idx)

        if not cap.isOpened():
            cap.release()
            continue

        success, frame = cap.read()
        if success and frame is not None:
            print(f'Camara inicializada en indice {idx}')
            return cap

        cap.release()

    return None

# =========================
# Registrar asistencia
# =========================

def markAttendance(name):
    archivo = 'registros/asistencia.csv'

    if not os.path.exists(archivo):
        with open(archivo, 'w') as f:
            f.write('Nombre,Fecha,Hora\n')

    with open(archivo, 'r+') as f:
        myDataList = f.readlines()
        nameList = []

        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])

        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            fecha = now.strftime('%Y-%m-%d')
            f.writelines(f'\n{name},{fecha},{dtString}')

            print(f'Asistencia registrada para {name}')


# =========================
# Codificaciones conocidas
# =========================

encodeListKnown, classNamesKnown = findEncodings(images, classNames)

if len(encodeListKnown) == 0:
    raise SystemExit('No se encontraron rostros validos en dataset.')

print('Codificación completada')

# =========================
# Iniciar cámara
# =========================
# Iniciar cámara
# =========================

cap = initCamera()

if cap is None:
    raise SystemExit('No se pudo inicializar la camara. Verifica permisos o si esta en uso por otra app.')

while True:
    success, img = cap.read()

    if not success or img is None:
        print('No se pudo leer un frame de la camara. Reintentando...')
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNamesKnown[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.rectangle(img, (x1, y2-35), (x2, y2), (0,255,0), cv2.FILLED)
            cv2.putText(img, name, (x1+6, y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 2)

            markAttendance(name)

        else:
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,0,255), 2)
            cv2.putText(img, 'DESCONOCIDO', (x1, y2-10), cv2.FONT_HERSHEY_COMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow('Sistema de Asistencia', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()