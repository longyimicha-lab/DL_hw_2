# Qwen3-0.6B Local Deployment

## Project Introduction

This project implements local deployment of the Qwen3-0.6B language model on an AutoDL GPU server.

The model is loaded using PyTorch and Hugging Face Transformers, and a web-based chatbot is built with Gradio.

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Qwen3-0.6B
- Gradio

## Hardware

- NVIDIA GeForce RTX 3080 Ti
- 12 GB VRAM
- AutoDL GPU Server

## Project Files

- `test_model.py`: Test local model inference.
- `app.py`: Launch the Gradio chatbot.
- `requirements.txt`: Python dependencies.

## Model Download

Download Qwen3-0.6B from:

https://huggingface.co/Qwen/Qwen3-0.6B

Model weights are not included in this repository.

## Usage

1. Install the dependencies.
2. Download the model weights.
3. Configure the model path in the Python scripts.
4. Run the inference test:

   python test_model.py

5. Launch the chatbot:

   python app.py
