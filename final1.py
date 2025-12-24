#!/usr/bin/env python
# coding: utf-8

# Import Library
from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
from pygame import mixer
import numpy as np
import argparse
import imutils
import time
import dlib
import cv2
import os

# --- KONFIGURASI PATH (WAJIB DIGANTI SESUAI LOKASI ASLI) ---
# Pastikan username kamu 'pi' atau 'pi-2', sesuaikan di sini:
USER_FOLDER = "/home/pi-2/drowsiness-detection-main/main/" 
# Atau jika foldermu beda, sesuaikan path ini:
# USER_FOLDER = "/home/pi/ProyekKantuk/"

MODEL_PATH = USER_FOLDER + "shape_predictor_68_face_landmarks.dat"
AUDIO_PATH = USER_FOLDER # Tempat file Beep.mp3 berada

# Delay agar sistem siap
time.sleep(10)

# --- TANDA KEHIDUPAN (DEBUG AWAL) ---
print("Sistem Mulai...")
# Gunakan try-except biar gak crash kalau file wav gak ada
try:
    # Asumsi ada file wav di folder yang sama
    os.system(f'aplay {USER_FOLDER}suara_alarm.wav &') 
    time.sleep(1)
except:
    pass

# --- 1. INISIALISASI AUDIO ---
print("[INFO] Memuat sistem audio...")
sound_beep = None
sound_yawn = None

try:
    mixer.init(frequency=44100, size=-16, channels=2, buffer=4096)
    
    # Load file
    # Pastikan nama file "Beep.mp3" benar (huruf besar/kecil berpengaruh di Linux!)
    sound_beep = mixer.Sound(AUDIO_PATH + 'Beep.mp3')
    sound_yawn = mixer.Sound(AUDIO_PATH + 'Beep.mp3') 
    
    print("[INFO] Audio berhasil dimuat!")
except Exception as e:
    print(f"[ERROR] Masalah Audio: {e}")
    # Kita tidak exit() di sini, biar program tetap jalan walau tanpa suara

# Flag Status
alarm_on = False
yawn_playing = False

# --- 2. FUNGSI PERHITUNGAN ---
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(inner):
    A = dist.euclidean(inner[13], inner[19])
    B = dist.euclidean(inner[14], inner[18])
    C = dist.euclidean(inner[15], inner[17])
    D = dist.euclidean(inner[12], inner[16])
    mar = (A + B + C) / (3.0 * D)
    return mar

# --- 3. KONFIGURASI THRESHOLD ---
EYE_AR_THRESH = 0.23
MOUTH_AR_THRESH = 0.5
EYE_AR_CONSEC_FRAMES = 10 # Saya naikkan sedikit biar tidak terlalu sensitif (bisa dikembalikan ke 2)
MAR_AR_Counter = 10      # Saya naikkan sedikit

counter = 0
yawn_count = 0

# --- 4. LOAD DETEKTOR WAJAH ---
# Cek eksistensi file model dengan path absolut
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] CRITICAL: File model tidak ditemukan di: {MODEL_PATH}")
    # Coba cari di folder saat ini sebagai cadangan
    if os.path.exists('shape_predictor_68_face_landmarks.dat'):
        MODEL_PATH = 'shape_predictor_68_face_landmarks.dat'
    else:
        # Jangan exit dulu, coba nyalakan kamera biar tau script jalan
        print("Model tidak ketemu, tapi kamera akan tetap dinyalakan untuk tes.")

print("[INFO] Loading predictor dlib...")
detector = dlib.get_frontal_face_detector()
# Hati-hati, jika model path salah, baris di bawah ini akan crash
try:
    predictor = dlib.shape_predictor(MODEL_PATH)
except:
    print("Gagal load predictor. Pastikan path benar.")
    exit() # Kalau ini gagal, baru kita exit

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(iStart, iEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# --- 5. MULAI STREAM VIDEO ---
print("[INFO] Menyalakan kamera...")
# Ini momen penentuan LED Nyala
vs = VideoStream(src=0).start()
time.sleep(1.0) 

while True:
    frame = vs.read()
    if frame is None:
        break

    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    rects = detector(gray, 0)
    
    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        inner = shape[iStart:iEnd]
        
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        mouthMAR = mouth_aspect_ratio(inner) 
        
        # Gambar garis (Tidak masalah tetap dijalankan di headless)
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        innerHull = cv2.convexHull(inner)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [innerHull], -1, (255, 255, 0), 1)
        
        # --- LOGIKA YAWN ---
        if mouthMAR > MOUTH_AR_THRESH:
            yawn_count += 1
            if yawn_count >= MAR_AR_Counter:
                cv2.putText(frame, "MENGUAP!", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if not yawn_playing and sound_yawn is not None: # Cek sound_yawn ada isinya gak
                    try:
                        sound_yawn.play()
                        yawn_playing = True
                    except: pass
        else:
            yawn_count = 0
            yawn_playing = False
            
        # --- LOGIKA KANTUK ---
        if ear < EYE_AR_THRESH:
            counter += 1
            if counter >= EYE_AR_CONSEC_FRAMES:
                cv2.putText(frame, "TERTIDUR!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if not alarm_on and sound_beep is not None:
                    try:
                        sound_beep.play(-1)
                        alarm_on = True
                    except: pass
        else:
            counter = 0
            if alarm_on and sound_beep is not None:
                try:
                    sound_beep.stop()
                    alarm_on = False
                except: pass

    # MATIKAN HEADLESS MODE
    # cv2.imshow("Frame", frame)
    # key = cv2.waitKey(1) & 0xFF
    # if key == ord("q"):
    #    break

# cv2.destroyAllWindows()
vs.stop()
mixer.quit()