from function import *
from sklearn.model_selection import train_test_split# train_test_split: divide il dataset in training e test.
from keras.utils import to_categorical # Per convertire le etichette in formato one-hot encoding
"""
One-hot encoding è una tecnica per rappresentare le etichette categoriali 
(es. classi come "A", "B", "C") in un formato numerico che i modelli di machine learning possono usare.
aiuta ad associare la probabilità alla classe
A → [1, 0, 0]
B → [0, 1, 0]
C → [0, 0, 1]
"""
from keras.models import Sequential # Per creare un modello sequenziale
from keras.layers import LSTM, Dense # Per aggiungere layer LSTM e Dense
from keras.callbacks import TensorBoard # Per monitorare l’addestramento con TensorBoard

#Crea un dizionario che associa ogni gesto (es. 'A', 'B', 'C') a un numero (es. 0, 1, 2).
label_map = {label:num for num, label in enumerate(actions)} 
# print(label_map)
#Caricamento dei dati
sequences, labels = [], []
for action in actions:
    for sequence in range(no_sequences):
        window = []
        for frame_num in range(sequence_length):
            file_path = os.path.join(DATA_PATH, action, str(sequence), "{}.npy".format(frame_num))
            #Per ogni gesto e sequenza, carica i 30 frame salvati come .npy.
            #Controlla che il file esista e abbia la forma corretta 
            # (63 valori = 21 landmark × 3 coordinate).
            #Se manca o è errato, lo sostituisce con un array di zeri.
            if os.path.exists(file_path):
                res = np.load(file_path, allow_pickle=True)
                if isinstance(res, np.ndarray) and res.shape == (63,):
                    window.append(res)
                else:
                    print(f"File non valido: {file_path} - shape: {res.shape}")
                    window.append(np.zeros(63))  # Riempimento
            else:
                print(f"File mancante: {file_path}")
                window.append(np.zeros(63))  # Riempimento
        #Aggiunge la sequenza e la sua etichetta alla lista.
        sequences.append(window)
        labels.append(label_map[action])

#X: array con tutte le sequenze.
#y: etichette convertite in formato one-hot.
#Divide i dati in training (95%) e test (5%).
X = np.array(sequences)
y = to_categorical(labels).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

#Imposta la directory per salvare i log di TensorBoard.
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)
#Modello sequenziale con 3 layer LSTM e 3 layer Dense.
#L’ultimo layer ha softmax per classificazione multi-classe.
#Trasforma l’output del modello in probabilità
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,63)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))
res = [.7, 0.2, 0.1]#è un esempio non serve
"""
Layer per layer:

Input Layer (implicito): accetta sequenze di forma (30, 63) → 30 frame, ciascuno con 63 valori (21 landmark × 3 coordinate).
LSTM #1: 64 unità, return_sequences=True → restituisce una sequenza per il prossimo LSTM.
LSTM #2: 128 unità, anche lui restituisce sequenze.
LSTM #3: 64 unità, return_sequences=False → restituisce solo il vettore finale (non più sequenze).
Dense #1: 64 neuroni, attivazione ReLU.
Dense #2: 32 neuroni, attivazione ReLU.
Dense #3 (Output): numero di neuroni = numero di classi (actions.shape[0]), attivazione softmax → produce probabilità per ogni gesto.
Relu ha questo andamento f(x)=max(0,x)
Softmax = attivazione per l’output (probabilità per ogni classe).

Contando anche l'input layer sono 7 layer
"""
#Usa l’ottimizzatore Adam e la funzione di perdita categorical_crossentropy.
#Addestra per 200 epoche.
#Durante ogni epoca, il modello vede tutte le istanze del dataset di training, quindi i dati sono gli stessi in ogni epoca. Quello che cambia è come il modello reagisce a quei dati, perché:
#Dopo ogni epoca, il modello aggiorna i suoi pesi (i parametri interni).
#Quindi, anche se i dati sono uguali, il modello migliora progressivamente la sua capacità di fare predizioni corrette.
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.fit(X_train, y_train, epochs=200, callbacks=[tb_callback])
#Mostra la struttura del modello.
model.summary()

#Salva la struttura del modello in formato JSON.
#Salva i pesi e la configurazione in un file .h5.
model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)
model.save('model.h5')

"""
il file .h5 contiene:

La struttura del modello (architettura dei layer).
I pesi di ogni layer (cioè ciò che il modello ha imparato).
La configurazione della compilazione (ottimizzatore, funzione di perdita, metriche).
Lo stato dell’addestramento (utile per riprendere il training da dove si era interrotto).
"""