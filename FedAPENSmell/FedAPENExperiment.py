"""Persistent private models and adaptive ensembles for a Flower client."""

from collections import OrderedDict
import random

import numpy as np
import torch
from flwr.client import NumPyClient
from flwr.common import ArrayRecord, ConfigRecord


def get_params(model):
    return [value.detach().cpu().numpy().copy() for value in model.state_dict().values()]


def set_params(model, parameters):
    updated = OrderedDict(
        (name, torch.as_tensor(array, dtype=current.dtype))
        for (name, current), array in zip(model.state_dict().items(), parameters, strict=True)
    )
    model.load_state_dict(updated, strict=True)


class FedAPENExperiment(NumPyClient):
    def __init__(
        self, shared_model, private_model, dataset, state, *, learning_rate=0.01,
        momentum=0.0, optimizer="sgd", epochs=5, adaptability_epochs=10,
        adaptability_learning_rate=0.001, lambda_init=0.5, device="cpu", seed=42,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.shared_model = shared_model.to(self.device)
        self.private_model = private_model.to(self.device)
        self.dataset = dataset
        self.state = state
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.optimizer_name = optimizer
        self.epochs = epochs
        self.adaptability_epochs = adaptability_epochs
        self.adaptability_learning_rate = adaptability_learning_rate
        self.seed = seed
        if "fedapen.private_model" in state:
            self.private_model.load_state_dict(state["fedapen.private_model"].to_torch_state_dict())
        personalization = state.get("fedapen.personalization", {})
        lambda_value = personalization.get("lambda_i", lambda_init)
        self.private_trained = personalization.get("private_trained", False)
        self.lambda_i = torch.tensor(lambda_value, device=self.device, dtype=torch.float64, requires_grad=True)
        self.shared_optimizer = self.create_optimizer(self.shared_model, learning_rate, momentum)
        self.private_optimizer = self.create_optimizer(self.private_model, learning_rate, momentum)
        self.save_state()

    def create_optimizer(self, model, learning_rate, momentum):
        if self.optimizer_name == "sgd":
            return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
        if self.optimizer_name == "adam":
            if momentum != 0:
                raise ValueError("momentum is only supported by SGD; use --momentum 0 with Adam.")
            return torch.optim.Adam(model.parameters(), lr=learning_rate)
        raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

    def save_state(self):
        private_state = OrderedDict(
            (name, value.detach().cpu().clone())
            for name, value in self.private_model.state_dict().items()
        )
        self.state["fedapen.private_model"] = ArrayRecord(private_state)
        self.state["fedapen.personalization"] = ConfigRecord({
            "lambda_i": self.lambda_i.item(),
            "private_trained": self.private_trained,
        })

    def seed_round(self, config):
        seed = self.seed + int(config.get("server_round", 0))
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def get_parameters(self, config):
        return get_params(self.shared_model)

    def fit(self, parameters, config):
        self.seed_round(config)
        set_params(self.shared_model, parameters)
        learning_rate = config.get("learning_rate", self.learning_rate)
        momentum = config.get("momentum", self.momentum)
        self.shared_optimizer = self.create_optimizer(self.shared_model, learning_rate, momentum)
        self.private_optimizer = self.create_optimizer(self.private_model, learning_rate, momentum)
        metrics = self.training_loop(
            self.dataset.train_dataloader(), config.get("epochs", self.epochs),
        )
        self.save_state()
        return get_params(self.shared_model), len(self.dataset.train_partition), metrics
