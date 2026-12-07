# src/my_project/main.py
import torch
def main():
    print("Hello from my-project!")
    # Check if CUDA is available
    if torch.cuda.is_available():
        cuda_version = torch.version.cuda
        print(f"PyTorch is using CUDA version: {cuda_version}")
    else:
        print("CUDA is not available.")    
    from torchvision.models import resnet18, ResNet18_Weights
    weights = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
    torch.save(weights, "resnet18_imagenet1k.pth")

if __name__ == "__main__":
    main()
    
