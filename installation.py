#!/bin/bash

# Installation script for Medical AI environment
echo "Installing required packages for Medical AI diagnosis prediction..."

# Update pip first
pip install --upgrade pip

# Core ML packages
echo "Installing core machine learning packages..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Transformers and related packages
echo "Installing transformers and related packages..."
pip install transformers>=4.36.0
pip install accelerate>=0.20.0
pip install datasets
pip install peft>=0.7.0

# Quantization support
echo "Installing quantization support..."
pip install bitsandbytes

# Data processing
echo "Installing data processing packages..."
pip install pandas
pip install numpy
pip install scikit-learn

# Progress bars and utilities
echo "Installing utilities..."
pip install tqdm
pip install matplotlib
pip install seaborn

# HuggingFace hub
echo "Installing HuggingFace hub..."
pip install huggingface_hub

# Optional: For better performance
echo "Installing optional performance packages..."
pip install xformers --index-url https://download.pytorch.org/whl/cu118

echo "✓ Installation complete!"
echo ""
echo "To verify installation, run:"
echo "python -c 'import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA available: {torch.cuda.is_available()}\")'"
echo "python -c 'import transformers; print(f\"Transformers: {transformers.__version__}\")'"
echo "python -c 'import bitsandbytes; print(\"BitsAndBytes: OK\")'"