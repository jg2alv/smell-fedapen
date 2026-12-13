"""CNN architectures shared by the baseline and FedAPEN experiments."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, resnet50

from DatasetConfig import DATASETS


class ImageClassifier(nn.Module):
    def build_head(self, input_shape, output_size):
        was_training = self.training
        self.eval()
        with torch.no_grad():
            features = self.forward_features(torch.zeros(1, *input_shape))
        self.train(was_training)
        self.fc = nn.Linear(features.shape[1], output_size)

    def forward(self, x):
        return self.fc(self.forward_features(x))


class FashionMNISTCNN(ImageClassifier):
    """Two 3x3 convolutions with six channels and stride two (Appendix A.2.1)."""

    def __init__(self, num_classes: int = 10, *, input_shape=(1, 28, 28)) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 6, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(6, 6, kernel_size=3, stride=2)
        self.build_head(input_shape, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return torch.flatten(x, start_dim=1)


class _SmallImageResNet(ImageClassifier):
    """Use a torchvision ResNet with a stem that preserves small image resolution."""

    def __init__(self, backbone, *, input_shape):
        super().__init__()
        backbone.conv1 = nn.Conv2d(
            input_shape[0], 64, kernel_size=3, stride=1, padding=1, bias=False,
        )
        nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        backbone.maxpool = nn.Identity()
        head = backbone.fc
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.fc = head

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CIFARResNet50(_SmallImageResNet):
    """ResNet-50 for 32×32 CIFAR-10 images."""

    def __init__(self, num_classes: int = 10, *, input_shape=(3, 32, 32)) -> None:
        super().__init__(resnet50(weights=None, num_classes=num_classes), input_shape=input_shape)


class MedMNISTResNet18(_SmallImageResNet):
    """ResNet-18 for 28×28 MedMNIST images."""

    def __init__(self, num_classes: int, *, input_shape=(3, 28, 28)) -> None:
        super().__init__(resnet18(weights=None, num_classes=num_classes), input_shape=input_shape)


# Each architecture returns flat features from forward_features before its linear head.
MODEL_FACTORIES = {
    "fashion-cnn": FashionMNISTCNN,
    "resnet50": CIFARResNet50,
    "resnet18": MedMNISTResNet18,
}


def create_model(dataset: str, initialization: str = "kaiming", *, output_size=None) -> nn.Module:
    spec = DATASETS[dataset]
    if output_size is None:
        output_size = spec.num_classes
    model = MODEL_FACTORIES[spec.model_name](output_size, input_shape=spec.input_shape)
    if initialization == "none":
        return model
    initializers = {"kaiming": nn.init.kaiming_normal_, "xavier": nn.init.xavier_normal_}
    initializer = initializers[initialization]
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            initializer(module.weight)
    return model
