#codice esecutivo che raccoglie i dati
#import dependency
"""
cv2: libreria OpenCV per l'elaborazione delle immagini.
numpy: per la gestione di array e operazioni numeriche.
os: per operazioni sul file system (es. gestione dei percorsi).
mediapipe: libreria di Google per il tracciamento di mani, volti, ecc.
"""
import cv2
import numpy as np
import os
import mediapipe as mp
"""
Inizializzazione di Mediapipe
drawing_utils: per disegnare i landmark (punti di riferimento) sulla mano.
drawing_styles: per applicare stili predefiniti ai disegni.
hands: modulo per il rilevamento delle mani.
"""
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

"""
Funzione per la rilevazione con Mediapipe
Prepara l'immagine per l'elaborazione.
Esegue la rilevazione con il modello Mediapipe.
Restituisce l'immagine modificata e i risultati.
"""
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # COLOR CONVERSION BGR 2 RGB
    image.flags.writeable = False                  # Image is no longer writeable
    results = model.process(image)                 # Make prediction
    image.flags.writeable = True                   # Image is now writeable 
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # COLOR COVERSION RGB 2 BGR
    return image, results

"""
Disegna i landmark stilizzati
Se sono stati rilevati landmark della mano, li disegna sull'immagine con stile.
I landmark sono i punti di riferimento che Mediapipe (o altri modelli di visione artificiale) 
rileva su una mano, volto o corpo per descriverne la posizione e la forma.
"""
def draw_styled_landmarks(image, results):
    if results.multi_hand_landmarks:
      for hand_landmarks in results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())

"""
Estrazione dei keypoints
Estrae le coordinate (x, y, z) di ciascun punto della mano.
Le appiattisce in un array 1D.
Se non ci sono landmark, restituisce un array di zeri.
"""
def extract_keypoints(results):
    if results.multi_hand_landmarks:
      for hand_landmarks in results.multi_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten() if hand_landmarks else np.zeros(21*3)
        return(np.concatenate([rh]))
# Path for exported data, numpy arrays
"""
Impostazioni per la raccolta dati
Specifica la cartella dove verranno salvati i dati raccolti.

Un file .npy è un formato binario usato da NumPy per salvare array in modo efficiente. È molto utile quando vuoi:

Salvare dati numerici (come coordinate, immagini, vettori, ecc.). sono valori normalizzati tra 0 e 1
Caricarli velocemente in un secondo momento.
Evitare di usare formati testuali più lenti come .csv o .txt.
"""
DATA_PATH = os.path.join('MP_Data') 

"""
Definizione delle azioni da riconoscere
"""
actions = np.array(['A','B','C'])

"""
Parametri per la raccolta
"""
no_sequences = 30

sequence_length = 30

