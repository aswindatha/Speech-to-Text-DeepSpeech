# Speech-to-Text Model

## Overview
This project is a DeepSpeech-based speech-to-text system that transcribes audio input from files or live microphone input. The model is trained using CNN + LSTM architecture and converted into DeepSpeech-compatible format for inference.

## Features
- Train a speech-to-text model using MFCC features and Deep Learning (CNN + LSTM).
- Convert trained model to DeepSpeech format (`.pbmm` and `.scorer`).
- Transcribe audio from files (`.wav`, `.flac`, `.mp3`).
- Live transcription using a microphone.

## Requirements
Ensure you have the following dependencies installed:

```bash
pip install tensorflow librosa numpy pyaudio deepspeech
```

For language model processing:

```bash
sudo apt install cmake gcc g++ libboost-all-dev
pip install kenlm
```

## Dataset Format
The dataset should be structured as follows:

```
train-data/
├── audio1.flac
├── audio1.txt  # Corresponding transcript
├── audio2.flac
├── audio2.txt
...
```

## Training the Model
To train the speech-to-text model, run:

```bash
python train.py
```
This will:
- Load and preprocess the dataset.
- Train a CNN + LSTM model.
- Save the model as `saved_model`.
- Convert the model to DeepSpeech format (`stt_model.pbmm`).
- Generate a scorer file (`stt_model.scorer`).

## Running the Model
Once trained, you can transcribe audio using:

```bash
python run-model.py
```

### Options:
- **Live Microphone Input**: Select option `1` when prompted.
- **Transcribe Audio Files**: Place `.wav`, `.flac`, or `.mp3` files in the `test-audio/` folder and select option `2`.

## Notes
- Ensure `stt_model.pbmm` and `stt_model.scorer` are in the working directory before running `run-model.py`.
- To improve accuracy, train with more data and adjust model parameters.

## License
This project is open-source and available for modification and improvement.

