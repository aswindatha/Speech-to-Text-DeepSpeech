import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Conv2D, MaxPooling2D, LSTM, Dense, TimeDistributed, Dropout

# Data Directory
DATA_DIR = "train-data"

# Load Dataset  
def load_data(data_dir):
    audio_data, transcripts = [], []
    
    for file in os.listdir(data_dir):
        if file.endswith(".flac"):
            file_path = os.path.join(data_dir, file)
            text_file = file.replace(".flac", ".txt")
            text_path = os.path.join(data_dir, text_file)

            if os.path.exists(text_path):
                y, sr = librosa.load(file_path, sr=16000)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
                
                with open(text_path, "r", encoding="utf-8") as f:
                    text = f.read().strip()

                audio_data.append(mfcc)
                transcripts.append(text)

    return np.array(audio_data, dtype="object"), transcripts

X_audio, Y_text = load_data(DATA_DIR)

# Model Architecture  
def create_model():
    model = keras.Sequential([
        Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(20, None, 1)),
        MaxPooling2D((2, 2)),

        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D((2, 2)),

        TimeDistributed(Dense(128, activation="relu")),
        Dropout(0.3),

        LSTM(128, return_sequences=True),
        LSTM(128, return_sequences=True),

        TimeDistributed(Dense(29, activation="softmax")) 
    ])
    return model

model = create_model()
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# Save Model as TensorFlow SavedModel  
tf.saved_model.save(model, "saved_model")

# Convert to .pbmm Format  
os.system("deepspeech-convert --convert_pb_to_pbmm saved_model stt_model.pbmm")

# Prepare Language Model Data  
with open("language_corpus.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(Y_text if Y_text else ["sample text", "speech recognition"]))

# Generate Scorer File  
os.system("lmplz --text language_corpus.txt --arpa lm.arpa --o 3")
os.system("build_binary lm.arpa stt_model.scorer")
