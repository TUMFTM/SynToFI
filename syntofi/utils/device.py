"""Device choice for training and inference: `auto` takes the GPU when one is visible, else the CPU."""
import torch

CHOICES = ("auto", "cuda", "cpu")


def resolve_device(name: str) -> str:
    """'auto' -> 'cuda' if available, else 'cpu'; an explicit 'cuda' without a GPU raises."""
    if name not in CHOICES:
        raise ValueError(f"device {name!r}: choose one of {CHOICES}")
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda, but no CUDA GPU is visible (CUDA_VISIBLE_DEVICES, driver, torch build)")
    return name
