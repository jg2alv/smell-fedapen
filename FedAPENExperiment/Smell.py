"""Private SMELL pair training and nearest-neighbor personalization."""

import random

import torch
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from Dataset import seed_worker
from Experiment import FedAPENExperiment, proximal_penalty, set_params


class PairDataset(Dataset):
    def __init__(self, partition, num_pairs, seed, *, transform):
        self.partition = partition.with_transform(transform)
        self.num_pairs = num_pairs
        self.seed = seed
        self.epoch = 0
        self.indices = {}
        for index, label in enumerate(partition["label"]):
            self.indices.setdefault(label, []).append(index)
        self.labels = tuple(self.indices)
        self.positive_labels = tuple(label for label, indices in self.indices.items() if len(indices) >= 2)

    @property
    def has_both_pair_types(self):
        return len(self.labels) >= 2 and bool(self.positive_labels)

    def __len__(self):
        return self.num_pairs

    def __getitem__(self, index):
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}")
        similar = index % 2 == 0
        if similar:
            label = rng.choice(self.positive_labels)
            first, second = rng.sample(self.indices[label], 2)
        else:
            first_label, second_label = rng.sample(self.labels, 2)
            first = rng.choice(self.indices[first_label])
            second = rng.choice(self.indices[second_label])
        return {
            "first": self.partition[first]["image"],
            "second": self.partition[second]["image"],
            "similar": int(similar),
        }


class PairPrototypeLoss(nn.Module):
    def __init__(self, embedding_size=64, similar_prototypes=2, dissimilar_prototypes=2):
        super().__init__()
        self.similar_prototypes = nn.Parameter(torch.cat([
            torch.zeros(1, embedding_size),
            torch.randn(similar_prototypes - 1, embedding_size),
        ]))
        self.dissimilar_prototypes = nn.Parameter(
            torch.randn(dissimilar_prototypes, embedding_size) + 2.0
        )

    def forward(self, first, second, labels):
        differences = torch.abs(first - second).unsqueeze(1)
        similar_distances = (differences - self.similar_prototypes).square().sum(dim=2)
        dissimilar_distances = (differences - self.dissimilar_prototypes).square().sum(dim=2)
        # Log-space form of the original 1 / (1 + distance**2) probabilities.
        similar_scores = -torch.log1p(similar_distances)
        dissimilar_scores = -torch.log1p(dissimilar_distances)
        denominator = torch.logsumexp(torch.cat([similar_scores, dissimilar_scores], dim=1), dim=1)
        log_similar = torch.logsumexp(similar_scores, dim=1) - denominator
        log_dissimilar = torch.logsumexp(dissimilar_scores, dim=1) - denominator
        return -torch.where(labels.bool(), log_similar, log_dissimilar).mean()


class PrivateSmellModel(nn.Module):
    def __init__(self, encoder, embedding_size=64):
        super().__init__()
        self.encoder = encoder
        self.pair_loss = PairPrototypeLoss(embedding_size)

    def forward(self, images):
        return self.encoder(images)


class FedAPENSmellExperiment(FedAPENExperiment):
    private_state_key = "fedapen_smell.private_model"
    personalization_state_key = "fedapen_smell.personalization"
    lambda_dtype = torch.float64

    def __init__(self, shared_model, private_model, dataset, state, **kwargs):
        config = state.get(self.personalization_state_key, {})
        self.private_trained = bool(config.get("private_trained", False))
        super().__init__(shared_model, private_model, dataset, state, **kwargs)

    def save_state(self):
        super().save_state()
        self.state[self.personalization_state_key]["private_trained"] = self.private_trained

    def train_round(self, data_loader, epochs, config):
        return self.training_loop(data_loader, epochs, proximal_mu=config.get("proximal_mu", 0.0))

    def training_loop(self, data_loader, epochs, *, proximal_mu=0.0):
        if proximal_mu != 0:
            global_parameters = tuple(weight.detach().clone() for weight in self.shared_model.parameters())
        pairs_per_batch = 200
        pairs = PairDataset(
            self.dataset.train_partition,
            len(data_loader) * pairs_per_batch,
            seed=random.randrange(2**32),
            transform=self.dataset.apply_train_transforms,
        )
        pair_loader = None
        if pairs.has_both_pair_types:
            pair_loader = DataLoader(
                pairs, batch_size=pairs_per_batch, num_workers=self.dataset.num_workers,
                worker_init_fn=seed_worker,
            )

        self.shared_model.train()
        self.private_model.train()
        shared_loss_sum = smell_loss_sum = 0.0
        num_images = num_pairs = shared_correct = 0
        for epoch in range(epochs):
            for batch in data_loader:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)
                self.shared_optimizer.zero_grad(set_to_none=True)
                logits = self.shared_model(images)
                loss = F.cross_entropy(logits, labels)
                if proximal_mu != 0:
                    loss = loss + proximal_penalty(self.shared_model, global_parameters, proximal_mu)
                loss.backward()
                self.shared_optimizer.step()

                shared_loss_sum += loss.item() * labels.numel()
                shared_correct += logits.argmax(dim=1).eq(labels).sum().item()
                num_images += labels.numel()

            if pair_loader is None:
                continue
            pairs.epoch = epoch
            for batch in pair_loader:
                first = batch["first"].to(self.device)
                second = batch["second"].to(self.device)
                similar = batch["similar"].to(self.device)
                self.private_optimizer.zero_grad(set_to_none=True)
                loss = self.private_model.pair_loss(
                    self.private_model(first), self.private_model(second), similar,
                )
                loss.backward()
                self.private_optimizer.step()

                smell_loss_sum += loss.item() * similar.numel()
                num_pairs += similar.numel()

        metrics = {
            "loss_shared": shared_loss_sum / num_images,
            "accuracy_shared": shared_correct / num_images,
            "smell_training_skipped": float(pair_loader is None),
        }
        if num_pairs:
            self.private_trained = True
            metrics["loss_smell"] = smell_loss_sum / num_pairs
        return metrics

    @torch.no_grad()
    def build_knn(self):
        embeddings, labels = [], []
        for batch in self.dataset.reference_dataloader():
            images = batch["image"].to(self.device)
            embeddings.append(self.private_model(images).cpu())
            labels.append(batch["label"])

        classifier = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
        classifier.fit(torch.cat(embeddings).numpy(), torch.cat(labels).numpy())
        return classifier

    @torch.no_grad()
    def predict(self, loader, classifier):
        """Return shared log-probabilities and private votes over the dataset classes."""
        shared_batches, private_batches, label_batches = [], [], []
        for batch in loader:
            images = batch["image"].to(self.device)
            shared = self.shared_model(images).double().log_softmax(dim=1)
            shared_batches.append(shared)
            label_batches.append(batch["label"].to(self.device))
            if classifier is not None:
                embedding = self.private_model(images).cpu().numpy()
                predicted = torch.as_tensor(
                    classifier.predict(embedding), dtype=torch.long, device=self.device,
                )
                votes = F.one_hot(predicted, num_classes=shared.size(1))
                private_batches.append(votes.to(dtype=shared.dtype))

        private = torch.cat(private_batches) if classifier is not None else None
        return torch.cat(shared_batches), private, torch.cat(label_batches)

    def learn_lambda(self, config, classifier):
        shared, private, labels = self.predict(self.dataset.adaptability_dataloader(), classifier)
        shared_true = shared.gather(1, labels[:, None]).squeeze(1).exp()
        private_true = private.gather(1, labels[:, None]).squeeze(1)
        optimizer = torch.optim.SGD(
            [self.lambda_i], lr=config.get("adaptability_learning_rate", self.adaptability_learning_rate),
        )
        # Keep some shared probability for classes the local 1-NN cannot predict.
        upper_bound = 1.0 - 1e-6
        with torch.no_grad():
            self.lambda_i.clamp_(0.0, upper_bound)
        for _ in range(config.get("adaptability_epochs", self.adaptability_epochs)):
            order = torch.randperm(labels.numel(), device=self.device)
            for indices in order.split(self.dataset.batch_size):
                optimizer.zero_grad(set_to_none=True)
                probability = (
                    (1 - self.lambda_i) * shared_true[indices] + self.lambda_i * private_true[indices]
                )
                loss = -probability.clamp_min(torch.finfo(probability.dtype).tiny).log().mean()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    self.lambda_i.clamp_(0.0, upper_bound)

    def evaluate(self, parameters, config):
        self.seed_round(config)
        set_params(self.shared_model, parameters)
        self.shared_model.eval()
        self.private_model.eval()
        classifier = None
        if self.private_trained:
            classifier = self.build_knn()
            if len(self.dataset.adaptability_partition):
                self.learn_lambda(config, classifier)
            self.save_state()

        shared, private, labels = self.predict(self.dataset.test_dataloader(), classifier)
        with torch.no_grad():
            combined = shared
            effective_lambda = 0.0
            if private is not None:
                weight = self.lambda_i
                combined = torch.logaddexp(shared + torch.log1p(-weight), private.log() + weight.log())
                effective_lambda = weight.item()

            predicted = combined.argmax(dim=1)
            loss = F.nll_loss(combined, labels).item()
            metrics = {
                "loss": loss,
                "accuracy": predicted.eq(labels).double().mean().item(),
                "accuracy_shared": shared.argmax(dim=1).eq(labels).double().mean().item(),
                "f1": float(f1_score(labels.cpu(), predicted.cpu(), average="macro", zero_division=0)),
                "lambda": effective_lambda,
                "smell_private_trained": float(self.private_trained),
            }
            if private is not None:
                metrics["accuracy_private"] = private.argmax(dim=1).eq(labels).double().mean().item()
        return loss, labels.numel(), metrics
