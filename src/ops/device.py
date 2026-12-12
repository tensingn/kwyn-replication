import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
    use_cuda = True
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    use_cuda = False
else:
    device = torch.device("cpu")
    use_cuda = False

print(f"Using device: {device}")