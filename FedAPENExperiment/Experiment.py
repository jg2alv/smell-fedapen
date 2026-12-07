"""Flower clients for baseline image classification and personalized FedAPEN."""

from collections import OrderedDict
import random

import numpy as np
import torch
from flwr.client import NumPyClient
from flwr.common import ArrayRecord, ConfigRecord
from sklearn.metrics import f1_score
from torch.nn import functional as F


def set_params(model, parameters):
    """Load Flower arrays using native zip and PyTorch state checks."""
    updated = OrderedDict(
        (name, torch.as_tensor(array, dtype=current.dtype))
        for (name, current), array in zip(model.state_dict().items(), parameters, strict=True)
    )
    model.load_state_dict(updated, strict=True)


def get_params(model):
    """Return independent CPU arrays suitable for transport by Flower."""
    return [value.detach().cpu().numpy().copy() for value in model.state_dict().values()]


def proximal_penalty(model, global_parameters, proximal_mu):
    squared_distance = sum(
        (local - global_weight).square().sum()
        for local, global_weight in zip(model.parameters(), global_parameters, strict=True)
    )
    return (proximal_mu / 2.0) * squared_distance


class ImageExperiment(NumPyClient):
    """Common Flower lifecycle for training and returning the shared model."""

    def __init__(
        self, shared_model, dataset, *, learning_rate, momentum, optimizer, epochs, device, seed,
    ):
        super().__init__()
        self.epochs = epochs
        self.device = torch.device(device)
        self.shared_model = shared_model.to(self.device)
        self.dataset = dataset
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.optimizer_name = optimizer
        self.seed = seed
        self.shared_optimizer = self.create_optimizer(self.shared_model, learning_rate, momentum)

    def create_optimizer(self, model, learning_rate, momentum):
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
        if self.optimizer_name == "adam":
            if momentum != 0:
                raise ValueError("momentum is only supported by SGD; use --momentum 0 with Adam.")
            return torch.optim.Adam(model.parameters(), lr=learning_rate)
        raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

    def reset_optimizers(self, learning_rate, momentum):
        self.shared_optimizer = self.create_optimizer(self.shared_model, learning_rate, momentum)

    def get_parameters(self, config):
        return get_params(self.shared_model)

    def fit(self, parameters, config):
        self.seed_round(config)
        set_params(self.shared_model, parameters)
        learning_rate = config.get("learning_rate", self.learning_rate)
        momentum = config.get("momentum", self.momentum)
        self.reset_optimizers(learning_rate, momentum)
        metrics = self.train_round(
            self.dataset.train_dataloader(), config.get("epochs", self.epochs), config,
        )
        return self.get_parameters(config), len(self.dataset.train_partition), metrics


class BaselineExperiment(ImageExperiment):
    """Image classification client supporting FedAvg and the FedProx objective."""

    def __init__(
        self, model, dataset, *, learning_rate=0.01, momentum=0.9, optimizer="sgd",
        epochs=1, device="cpu", seed=42,
    ):
        super().__init__(
            model, dataset, learning_rate=learning_rate, momentum=momentum,
            optimizer=optimizer, epochs=epochs, device=device, seed=int(seed),
        )
        self.criterion = torch.nn.CrossEntropyLoss()

    def seed_round(self, config):
        round_seed = int(config.get("seed", self.seed)) + int(config.get("server_round", 0))
        random.seed(round_seed)
        np.random.seed(round_seed)
        torch.manual_seed(round_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(round_seed)

    def train_round(self, data_loader, epochs, config):
        proximal_mu = config.get("proximal_mu", 0.0)
        global_parameters = None
        if proximal_mu != 0:
            global_parameters = tuple(weight.detach().clone() for weight in self.shared_model.parameters())
        _, metrics = self.training_loop(
            data_loader, epochs=epochs, proximal_mu=proximal_mu, global_parameters=global_parameters,
        )
        return metrics

    def training_loop(self, data_loader, *, epochs=None, proximal_mu=0.0, global_parameters=None):
        """Minimize CE + mu/2 * ||w-w_global||² over all requested epochs."""
        epochs = self.epochs if epochs is None else epochs
        if proximal_mu != 0:
            global_parameters = tuple(weight.detach().to(self.device) for weight in global_parameters)

        self.shared_model.train()
        total_loss, correct, num_examples = 0.0, 0, 0
        for _ in range(epochs):
            for batch in data_loader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                self.shared_optimizer.zero_grad(set_to_none=True)
                outputs = self.shared_model(images)
                loss = self.criterion(outputs, labels)
                if proximal_mu != 0:
                    loss = loss + proximal_penalty(self.shared_model, global_parameters, proximal_mu)
                loss.backward()
                self.shared_optimizer.step()

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                num_examples += batch_size

        loss = total_loss / num_examples
        return float(loss), {"loss": float(loss), "accuracy": correct / num_examples}

    def evaluate(self, parameters, config):
        set_params(self.shared_model, parameters)
        loss, metrics = self.validation_loop(self.dataset.test_dataloader())
        return loss, len(self.dataset.test_partition), metrics

    def validation_loop(self, data_loader):
        """Return sample-weighted mean CE, accuracy and macro F1, without mu."""
        self.shared_model.eval()
        total_loss, correct, num_examples = 0.0, 0, 0
        predictions, labels_all = [], []
        with torch.no_grad():
            for batch in data_loader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                outputs = self.shared_model(images)
                batch_size = labels.size(0)
                total_loss += self.criterion(outputs, labels).item() * batch_size
                predicted = outputs.argmax(dim=1)
                correct += (predicted == labels).sum().item()
                num_examples += batch_size
                predictions.extend(predicted.cpu().tolist())
                labels_all.extend(labels.cpu().tolist())

        loss = total_loss / num_examples
        return float(loss), {
            "loss": float(loss),
            "accuracy": correct / num_examples,
            "f1": float(f1_score(labels_all, predictions, average="macro")),
        }


class FedAPENExperiment(ImageExperiment):
    private_state_key = "fedapen.private_model"
    personalization_state_key = "fedapen.personalization"
    lambda_dtype = None

    def __init__(
        self, shared_model, private_model, dataset, state, *, learning_rate=0.01,
        momentum=0.0, optimizer="sgd", epochs=5, adaptability_epochs=10,
        adaptability_learning_rate=0.001, lambda_init=0.5, device="cpu", seed=42,
    ):
        super().__init__(
            shared_model, dataset, learning_rate=learning_rate, momentum=momentum,
            optimizer=optimizer, epochs=epochs, device=device, seed=seed,
        )
        self.private_model = private_model.to(self.device)
        self.state = state
        self.adaptability_epochs = adaptability_epochs
        self.adaptability_learning_rate = adaptability_learning_rate
        if self.private_state_key in state:
            self.private_model.load_state_dict(state[self.private_state_key].to_torch_state_dict())
        lambda_value = lambda_init
        if self.personalization_state_key in state:
            lambda_value = state[self.personalization_state_key]["lambda_i"]
        self.lambda_i = torch.tensor(
            [lambda_value], device=self.device, dtype=self.lambda_dtype, requires_grad=True,
        )
        self.private_optimizer = self.create_optimizer(self.private_model, learning_rate, momentum)
        self.lambda_optimizer = torch.optim.SGD([self.lambda_i], lr=adaptability_learning_rate)
        self.save_state()

    def reset_optimizers(self, learning_rate, momentum):
        super().reset_optimizers(learning_rate, momentum)
        self.private_optimizer = self.create_optimizer(self.private_model, learning_rate, momentum)

    def save_state(self):
        private_state = OrderedDict(
            (name, value.detach().cpu().clone())
            for name, value in self.private_model.state_dict().items()
        )
        self.state[self.private_state_key] = ArrayRecord(private_state)
        self.state[self.personalization_state_key] = ConfigRecord({"lambda_i": self.lambda_i.item()})

    def seed_round(self, config):
        seed = self.seed + int(config.get("server_round", 0))
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def fit(self, parameters, config):
        result = super().fit(parameters, config)
        self.save_state()
        return result

    def train_round(self, data_loader, epochs, config):
        return self.training_loop(data_loader, epochs)

    def training_loop(self, data_loader, epochs):
        self.private_model.train()
        self.shared_model.train()
        weight = self.lambda_i.detach()
        private_loss_sum, shared_loss_sum = 0.0, 0.0
        private_correct, shared_correct, num_examples = 0, 0, 0
        for _ in range(epochs):
            for batch in data_loader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                self.private_optimizer.zero_grad(set_to_none=True)
                self.shared_optimizer.zero_grad(set_to_none=True)
                private_logits = self.private_model(images)
                shared_logits = self.shared_model(images)
                private_ensemble = weight * private_logits + (1 - weight) * shared_logits.detach()
                shared_ensemble = weight * private_logits.detach() + (1 - weight) * shared_logits
                private_loss = (
                    F.cross_entropy(private_logits, labels)
                    + F.kl_div(F.log_softmax(private_logits, dim=1),
                               F.softmax(shared_logits.detach(), dim=1), reduction="batchmean")
                    + F.cross_entropy(private_ensemble, labels)
                )
                shared_loss = (
                    F.cross_entropy(shared_logits, labels)
                    + F.kl_div(F.log_softmax(shared_logits, dim=1),
                               F.softmax(private_logits.detach(), dim=1), reduction="batchmean")
                    + F.cross_entropy(shared_ensemble, labels)
                )
                private_loss.backward()
                shared_loss.backward()
                self.private_optimizer.step()
                self.shared_optimizer.step()
                batch_size = labels.size(0)
                private_loss_sum += private_loss.item() * batch_size
                shared_loss_sum += shared_loss.item() * batch_size
                private_correct += (private_logits.argmax(1) == labels).sum().item()
                shared_correct += (shared_logits.argmax(1) == labels).sum().item()
                num_examples += batch_size
        return {
            "loss_private": private_loss_sum / num_examples,
            "loss_shared": shared_loss_sum / num_examples,
            "accuracy_private": private_correct / num_examples,
            "accuracy_shared": shared_correct / num_examples,
        }

    def learn_lambda(self, config):
        self.private_model.eval()
        self.shared_model.eval()
        self.lambda_optimizer = torch.optim.SGD(
            [self.lambda_i], lr=config.get("adaptability_learning_rate", self.adaptability_learning_rate),
        )
        loader = self.dataset.adaptability_dataloader()
        for _ in range(config.get("adaptability_epochs", self.adaptability_epochs)):
            for batch in loader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                with torch.no_grad():
                    private_logits = self.private_model(images)
                    shared_logits = self.shared_model(images)
                self.lambda_optimizer.zero_grad(set_to_none=True)
                logits = self.lambda_i * private_logits + (1 - self.lambda_i) * shared_logits
                F.cross_entropy(logits, labels).backward()
                self.lambda_optimizer.step()
                with torch.no_grad():
                    self.lambda_i.clamp_(0.0, 1.0)

    def evaluate(self, parameters, config):
        self.seed_round(config)
        set_params(self.shared_model, parameters)
        self.learn_lambda(config)
        self.save_state()
        loss_sum, num_examples = 0.0, 0
        predictions, all_labels = [], []
        with torch.no_grad():
            for batch in self.dataset.test_dataloader():
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                logits = (
                    self.lambda_i * self.private_model(images)
                    + (1 - self.lambda_i) * self.shared_model(images)
                )
                loss_sum += F.cross_entropy(logits, labels).item() * labels.size(0)
                num_examples += labels.size(0)
                predictions.extend(logits.argmax(1).cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
        loss = loss_sum / num_examples
        accuracy = sum(pred == label for pred, label in zip(predictions, all_labels)) / num_examples
        return loss, num_examples, {
            "loss": loss, "accuracy": accuracy,
            "f1": float(f1_score(all_labels, predictions, average="macro", zero_division=0)),
            "lambda": self.lambda_i.item(),
        }
