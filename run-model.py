import os
import deepspeech
import numpy as np
import librosa
import wave
import pyaudio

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
    print(f"Processing: {file_path}")
    y, sr = librosa.load(file_path, sr=16000)
    audio_data = (y * 32767).astype(np.int16)
    text = ds_model.stt(audio_data)
    print("\nTranscription:", text)

# Function for Live Microphone Input  
def transcribe_mic():
    print("Listening... Press 'q' to quit.")

    chunk = 1024  
    format = pyaudio.paInt16
    channels = 1
    rate = 16000

    audio = pyaudio.PyAudio()
    stream = audio.open(format=format, channels=channels, rate=rate, input=True, frames_per_buffer=chunk)

    frames = []

    while True:
        data = stream.read(chunk)
        frames.append(data)

        audio_data = np.frombuffer(data, dtype=np.int16)
        text = ds_model.stt(audio_data)
        print("Live Transcription:", text)

        if "q" in text.lower():
            break

    stream.stop_stream()
    stream.close()
    audio.terminate()

# Main Execution  
print("Choose Mode:\n1. Live Microphone Input\n2. Transcribe Audio Files in 'test-audio' Folder")
choice = input("Enter option (1/2): ").strip()

if choice == "1":
    transcribe_mic()
elif choice == "2":
    test_audio_folder = "test-audio"
    if not os.path.exists(test_audio_folder):
        print("test-audio folder not found.")
        exit()

    audio_files = [f for f in os.listdir(test_audio_folder) if f.endswith((".wav", ".flac", ".mp3"))]
    if not audio_files:
        print("No audio files found in test-audio.")
        exit()

    for file in audio_files:
        transcribe_audio(os.path.join(test_audio_folder, file))
else:
    print("Invalid option.")
