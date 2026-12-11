"""CNN architectures shared by the baseline and FedAPEN experiments."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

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


class CIFARCNN(ImageClassifier):
    """The homogeneous CNN2_BN used in the supplied implementation."""

    def __init__(self, num_classes: int = 10, *, input_shape=(3, 32, 32)) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(input_shape[0], 64, 3), nn.BatchNorm2d(64), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(64, 128, 3), nn.BatchNorm2d(128), nn.ReLU())
        self.conv3 = nn.Sequential(nn.Conv2d(128, 256, 3), nn.BatchNorm2d(256), nn.ReLU())
        self.maxpool = nn.MaxPool2d(2, 2)
        self.build_head(input_shape, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.conv1(x))
        x = self.maxpool(self.conv2(x))
        x = self.conv3(x)
        return torch.flatten(x, start_dim=1)


class MedMNISTResNet18(ImageClassifier):
    """ResNet-18 with a stem adapted to small MedMNIST images."""

    def __init__(self, num_classes: int, *, input_shape=(3, 28, 28)) -> None:
        super().__init__()
        backbone = resnet18(weights=None, num_classes=num_classes)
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


# Each architecture returns flat features from forward_features before its linear head.
MODEL_FACTORIES = {
    "fashion-cnn": FashionMNISTCNN,
    "cifar-cnn": CIFARCNN,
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
