"""Source, label space, input shape and transforms for image datasets."""

from dataclasses import dataclass

from torchvision.transforms import Compose, Normalize, RandomCrop, RandomHorizontalFlip, ToTensor


Normalization = tuple[tuple[float, ...], tuple[float, ...]]
MEDMNIST_NORMALIZATION = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


@dataclass(frozen=True)
class DatasetSpec:
    hub_path: str | None
    input_shape: tuple[int, int, int]
    num_classes: int
    model_name: str
    image_column: str
    baseline_normalization: Normalization
    fedapen_normalization: Normalization


DATASETS = {
    "fashion-mnist": DatasetSpec(
        hub_path="zalando-datasets/fashion_mnist", input_shape=(1, 28, 28),
        num_classes=10, model_name="fashion-cnn", image_column="image",
        baseline_normalization=((0.1307,), (0.3081,)),
        fedapen_normalization=((0.2860,), (0.3205,)),
    ),
    "cifar10": DatasetSpec(
        hub_path="uoft-cs/cifar10", input_shape=(3, 32, 32),
        num_classes=10, model_name="cifar-cnn", image_column="img",
        baseline_normalization=((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        fedapen_normalization=((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ),
    "bloodmnist": DatasetSpec(
        hub_path=None, input_shape=(3, 28, 28),
        num_classes=8, model_name="resnet18", image_column="image",
        baseline_normalization=MEDMNIST_NORMALIZATION,
        fedapen_normalization=MEDMNIST_NORMALIZATION,
    ),
    "pathmnist": DatasetSpec(
        hub_path=None, input_shape=(3, 28, 28),
        num_classes=9, model_name="resnet18", image_column="image",
        baseline_normalization=MEDMNIST_NORMALIZATION,
        fedapen_normalization=MEDMNIST_NORMALIZATION,
    ),
}


def prepare_image_partition(partition, spec):
    if spec.image_column != "image" and "image" not in partition.column_names:
        return partition.rename_column(spec.image_column, "image")
    return partition


def image_transforms(spec, *, augment, fedapen):
    normalization = spec.fedapen_normalization if fedapen else spec.baseline_normalization
    evaluation = Compose([ToTensor(), Normalize(*normalization)])
    training = evaluation
    if augment:
        training = Compose([
            RandomCrop(spec.input_shape[-2:], padding=4), RandomHorizontalFlip(),
            ToTensor(), Normalize(*normalization),
        ])
    return training, evaluation
