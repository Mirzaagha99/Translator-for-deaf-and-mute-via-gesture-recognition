#questa funzione definisce le funzione e i parametri per raccogliere i parametri
from function import *
from time import sleep

"""
Creazione delle cartelle
"""
for action in actions: 
    for sequence in range(no_sequences):
        try: 
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))# Crea una cartella per ogni sequenza di ogni azione
        except:
            pass# Ignora l'errore se la cartella esiste già

# cap = cv2.VideoCapture(0)
# Set mediapipe model 
"""
Inizializzazione del modello Mediapipe
"""
with mp_hands.Hands(
    model_complexity=0, # Modello semplice (più veloce)
    min_detection_confidence=0.5, # Soglia minima per rilevare la mano
    min_tracking_confidence=0.5) as hands: # Soglia minima per tracciare la mano
    
    # NEW LOOP
    """
    MP_Data/
        A/
            0/
                0.npy
                1.npy
                ...
            1/
            ...
        B/
        C/
    """
    # Loop through actions
    for action in actions: # Cicla tra le azioni (es. 'A', 'B', 'C')
        for sequence in range(no_sequences): # Cicla tra le immagini (es. 0-29)
            # Loop through video length aka sequence length
            for frame_num in range(sequence_length): # Cicla tra i frame (es. 0-29)

                

                # Read feed
                # ret, frame = cap.read()
                """
                #Lettura del frame
                """
                frame=cv2.imread('Image/{}/{}.png'.format(action,sequence))
                # frame=cv2.imread('{}{}.png'.format(action,sequence))
                # frame=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

                # Make detections
                """
                Elaborazione con Mediapipe
                """
                image, results = mediapipe_detection(frame, hands) # Applica il modello Mediapipe
#                 print(results)

                # Draw landmarks
                draw_styled_landmarks(image, results) # Disegna i punti della mano sull'immagine
                
                # NEW Apply wait logic
                """
                Messaggi a schermo
                """
                if frame_num == 0:
                    cv2.putText(image, 'STARTING COLLECTION', (120,200), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
                    cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15,12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                    cv2.waitKey(200)
                else: 
                    cv2.putText(image, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15,12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    # Show to screen
                    cv2.imshow('OpenCV Feed', image)
                
                # NEW Export keypoints
                """
                Salvataggio dei keypoints
                """
                keypoints = extract_keypoints(results) # Estrae i punti della mano
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num)) # Percorso per salvare il file
                np.save(npy_path, keypoints) # Salva i keypoints come file .npy

                # Break gracefully
                #Uscita e pulizia
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
                    
    # cap.release()
    cv2.destroyAllWindows() # Chiude tutte le finestre di OpenCV


