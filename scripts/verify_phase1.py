import sys
import torch
import torchaudio
import torchvision

print("=" * 45)
print("VOICEGUARD AI - ENVIRONMENT CHECK")
print("=" * 45)

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("TorchAudio:", torchaudio.__version__)
print("TorchVision:", torchvision.__version__)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA runtime:", torch.version.cuda)

    x = torch.randn(2, 2, device="cuda")
    y = torch.randn(2, 2, device="cuda")
    print("GPU calculation:", torch.mm(x, y))
    print("GPU test: PASSED")
else:
    print("GPU test: NOT AVAILABLE - CPU fallback remains possible")

print("=" * 45)
