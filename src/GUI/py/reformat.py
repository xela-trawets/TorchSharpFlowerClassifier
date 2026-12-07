import struct
import torch
from torchvision.models import resnet18, ResNet18_Weights

def write_leb128(f, value):
    while True:
        byte = value & 0x7F
        value >>= 7
        if value != 0:
            byte |= 0x80
        f.write(bytes([byte]))
        if value == 0:
            break

# Mapping of PyTorch dtype to TorchSharp ScalarType enum
DTYPE_MAP = {
    torch.uint8: 0,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.float16: 5,
    torch.float32: 6,
    torch.float64: 7,
    torch.bool: 11,
    torch.bfloat16: 15,
}

state_dict = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()

with open("resnet18_imagenet1k.dat", "wb") as f:
    write_leb128(f, len(state_dict))
    for name, tensor in state_dict.items():
        t = tensor.detach().cpu().contiguous()
        name_bytes = name.encode("utf-8")
        write_leb128(f, len(name_bytes))
        f.write(name_bytes)
        write_leb128(f, DTYPE_MAP[t.dtype])
        write_leb128(f, t.ndim)
        for dim in t.shape:
            write_leb128(f, dim)
        f.write(t.numpy().tobytes())

print(f"Saved {len(state_dict)} entries to resnet18_imagenet1k.dat")