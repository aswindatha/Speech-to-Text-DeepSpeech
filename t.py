import os
import deepspeech
import numpy as np
import librosa

# Load DeepSpeech Model  
MODEL_PATH = "stt_model.pbmm"
SCORER_PATH = "stt_model.scorer"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCORER_PATH):
    print("Model files not found. Ensure stt_model.pbmm and stt_model.scorer are in the directory.")
    exit()

print("Loading Speech-to-Text Model...")
ds_model = deepspeech.Model(MODEL_PATH)
ds_model.enableExternalScorer(SCORER_PATH)

# Function to Transcribe Audio File  
def transcribe_audio(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    audio_data = (y * 32767).astype(np.int16)
    return ds_model.stt(audio_data)

# Function to Evaluate Model Accuracy
def evaluate_model():
    train_data_folder = "train-data"
    if not os.path.exists(train_data_folder):
        print("train-data folder not found.")
        return

    audio_files = [f for f in os.listdir(train_data_folder) if f.endswith(".flac")]
    if not audio_files:
        print("No audio files found in train-data.")
        return

    total_files = len(audio_files)
    correct_predictions = 0

    for file in audio_files:
        audio_path = os.path.join(train_data_folder, file)
        transcript_path = os.path.splitext(audio_path)[0] + ".txt"

        if not os.path.exists(transcript_path):
            print(f"Transcript file missing for {file}")
            continue

        with open(transcript_path, "r", encoding="utf-8") as f:
            actual_text = f.read().strip()

        predicted_text = transcribe_audio(audio_path)

        if predicted_text.lower() == actual_text.lower():
            correct_predictions += 1

    accuracy = (correct_predictions / total_files) * 100 if total_files > 0 else 0
    print(f"\nModel Accuracy: {accuracy:.2f}%")

# Run Accuracy Evaluation
evaluate_model()
