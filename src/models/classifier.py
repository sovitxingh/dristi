import torch.nn as nn
import torch.optim as optim
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

def create_model(num_classes: int, 
                 device: str) -> nn.Module:
    weights=MobileNet_V3_Large_Weights.DEFAULT
    model = mobilenet_v3_large(weights=weights)

    for param in model.parameters():
        param.requires_grad = True

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    model.to(device)
    return model

def get_optimizer(model, 
                  lr_base: float, 
                  lr_head: float, 
                  weight_decay: float) -> optim.Optimizer:
    head_params = list(map(id, model.classifier.parameters()))
    base_params = list(filter(lambda p: id(p) not in head_params, model.parameters()))

    optimizer = optim.Adam([
        {'params': base_params, 'lr': lr_base},
        {'params': model.classifier.parameters(), 'lr': lr_head}
    ], weight_decay=weight_decay)
    return optimizer

def get_criterion() -> nn.Module:
    return nn.CrossEntropyLoss()

if __name__ == "__main__":
    # Quick smoke test
    import torch
    
    test_device = "cuda" if torch.cuda.is_available() else "cpu"
    test_model = create_model(num_classes=10, device=test_device)
    
    # Create a dummy image (Batch size 1, 3 channels, 224x224)
    dummy_input = torch.randn(1, 3, 224, 224).to(test_device)
    output = test_model(dummy_input)
    
    print(f"Model created and moved to: {test_device}")
    print(f"Output shape: {output.shape}") # Should be [1, 10]
