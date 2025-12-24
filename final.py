#!/usr/bin/env python
# coding: utf-8

# Import Library
from scipy.spatial import distance as dist
from imutils.video import VideoStream
from imutils import face_utils
from pygame import mixer  # Library untuk Audio
import numpy as np
import argparse
import imutils
import time
time.sleep(10)
import dlib
import cv2
import os

# --- 1. INISIALISASI AUDIO ---
print("[INFO] Memuat sistem audio...")
try:
    # Set buffer agak besar agar bluetooth/usb tidak telat
    mixer.init(frequency=44100, size=-16, channels=2, buffer=4096)
    
    # Gunakan Path LENGKAP agar aman saat autostart
    # (Pastikan file Beep.mp3 ada di folder main)
    base_path = "/home/pi-2/drowsiness-detection-main/main/"
    
    # Load file yang sama untuk keduanya
    sound_beep = mixer.Sound(base_path + 'Beep.mp3')
    sound_yawn = mixer.Sound(base_path + 'Beep.mp3') 
    
    print("[INFO] Audio berhasil dimuat!")
except Exception as e:
    print(f"[ERROR] Masalah Audio: {e}")

# Flag/Penanda Status Audio agar tidak bunyi berulang-ulang (stuttering)
alarm_on = False
yawn_playing = False

# --- 2. FUNGSI PERHITUNGAN ASPEK RASIO ---
def eye_aspect_ratio(eye):
    # Jarak vertikal mata
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    # Jarak horizontal mata
    C = dist.euclidean(eye[0], eye[3])
    # Hitung EAR
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(inner):
    # Menggunakan Inner Lips (Bibir Dalam) titik 60-68
    # Indeks array inner (offset -48 dari dlib)
    
    # Jarak Vertikal Bibir
    A = dist.euclidean(inner[13], inner[19]) # 61->67
    B = dist.euclidean(inner[14], inner[18]) # 62->66
    C = dist.euclidean(inner[15], inner[17]) # 63->65
    
    # Jarak Horizontal (Ujung Kiri ke Kanan Dalam)
    D = dist.euclidean(inner[12], inner[16]) # 60->64
    
    # Hitung MAR
    mar = (A + B + C) / (3.0 * D)
    return mar

# --- 3. KONFIGURASI THRESHOLD ---
EYE_AR_THRESH = 0.23      # Batas mata tertutup
MOUTH_AR_THRESH = 0.5     # Batas mulut terbuka (menguap)
EYE_AR_CONSEC_FRAMES = 2 # Berapa frame mata tutup baru bunyi
MAR_AR_Counter = 1       # Berapa frame mulut buka baru bunyi

# Variabel penghitung frame
counter = 0
yawn_count = 0

# --- 4. LOAD DETEKTOR WAJAH ---
path = 'shape_predictor_68_face_landmarks.dat' 

if not os.path.exists(path):
    print(f"[ERROR] File '{path}' tidak ditemukan!")
    exit()

print("[INFO] Loading predictor dlib...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(path)

# Ambil indeks titik wajah
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(iStart, iEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# --- 5. MULAI STREAM VIDEO ---
print("[INFO] Menyalakan kamera...")
vs = VideoStream(src=0).start()
time.sleep(1.0) # Pemanasan sensor kamera

while True:
    frame = vs.read()
    if frame is None:
        break

    # Resize agar proses lebih ringan di Raspberry Pi
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Deteksi wajah
    rects = detector(gray, 0)
    
    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # Ambil koordinat mata dan mulut
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        inner = shape[iStart:iEnd]
        
        # Hitung rasio
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        mouthMAR = mouth_aspect_ratio(inner) 
        
        # Gambar garis (Visualisasi)
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        innerHull = cv2.convexHull(inner)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [innerHull], -1, (255, 255, 0), 1)
        
        # ------------------------------------------------
        # LOGIKA DETEKSI MENGUAP (YAWN) + AUDIO
        # ------------------------------------------------
        if mouthMAR > MOUTH_AR_THRESH:
            yawn_count += 1
            if yawn_count >= MAR_AR_Counter:
                cv2.putText(frame, "!! MENGUAP TERDETEKSI !!", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Mainkan audio SEKALI saja saat kejadian
                if not yawn_playing:
                    try:
                        sound_yawn.play()
                    except: pass
                    yawn_playing = True
        else:
            yawn_count = 0
            yawn_playing = False # Reset agar bisa bunyi lagi nanti
            
        # ------------------------------------------------
        # LOGIKA DETEKSI KANTUK (MATA) + AUDIO
        # ------------------------------------------------
        if ear < EYE_AR_THRESH:
            counter += 1
            if counter >= EYE_AR_CONSEC_FRAMES:
                cv2.putText(frame, "!! TERDETEKSI TERTIDUR !!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Mainkan audio LOOPING (Terus menerus)
                if not alarm_on:
                    try:
                        sound_beep.play(-1) # -1 artinya loop infinite
                    except: pass
                    alarm_on = True
        else:
            counter = 0
            # Matikan alarm jika mata sudah terbuka
            if alarm_on:
                try:
                    sound_beep.stop()
                except: pass
                alarm_on = False
            
        # Tampilkan Nilai EAR dan MAR di layar (Untuk Debugging/Kalibrasi)
        cv2.putText(frame, "EAR: {:.2f}".format(ear), (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.putText(frame, "MAR: {:.2f}".format(mouthMAR), (300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    # Tampilkan jendela video
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    
    # Tekan 'q' untuk keluar
    if key == ord("q"):
        break

# Bersihkan memori saat keluar
cv2.destroyAllWindows()
vs.stop()
mixer.quit()