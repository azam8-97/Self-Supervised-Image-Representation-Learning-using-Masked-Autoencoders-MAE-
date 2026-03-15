# Masked Autoencoder (MAE) Gradio Demo

This project deploys a trained Masked Autoencoder (MAE) model with a Gradio web interface.

## Files

- `app.py`: Self-contained app with MAE model classes and Gradio UI.
- `requirements.txt`: Python dependencies.
- `mae_model.pth`: Trained model weights file.

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

```bash
python app.py
```

Gradio will print a local URL in the terminal (usually `http://127.0.0.1:7860`).

## How It Works

- Upload an image.
- Choose a masking ratio using the slider.
- The app shows:
  - Masked Input
  - MAE Reconstruction
  - Original Image

## Notes for GitHub

- Keep `mae_model.pth` in the repository root (same folder as `app.py`) so loading works with:

```python
torch.load("mae_model.pth", map_location=DEVICE)
```

- If repository size is an issue, store model weights in a release asset or cloud storage and load them from a URL.
