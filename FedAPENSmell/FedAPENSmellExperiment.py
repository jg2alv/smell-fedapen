"""FedAPEN client with a private SMELL encoder and 1-NN classifier."""

import random

import torch
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from torch.nn import functional as F
from torch.utils.data import DataLoader

from FedAPENDataset import seed_worker
from FedAPENExperiment import FedAPENExperiment, set_params
from SmellDataset import PairDataset


class FedAPENSmellExperiment(FedAPENExperiment):
    def training_loop(self, data_loader, epochs):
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
        shared_batches, private_batches, label_batches = [], [], []
        for batch in loader:
            images = batch["image"].to(self.device)
            shared = self.shared_model(images).double().log_softmax(dim=1)
            shared_batches.append(shared)
            label_batches.append(batch["label"].to(self.device))
            if classifier is not None:
                embedding = self.private_model(images).cpu().numpy()
                private_batches.append(torch.as_tensor(
                    classifier.predict(embedding), dtype=torch.long, device=self.device,
                ))

        private = torch.cat(private_batches) if classifier is not None else None
        return torch.cat(shared_batches), private, torch.cat(label_batches)

    def learn_lambda(self, config, classifier):
        shared, private, labels = self.predict(self.dataset.adaptability_dataloader(), classifier)
        shared_true = shared.gather(1, labels[:, None]).squeeze(1).exp()
        private_true = private.eq(labels).to(shared_true.dtype)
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
            self.learn_lambda(config, classifier)
            self.save_state()

        shared, private, labels = self.predict(self.dataset.test_dataloader(), classifier)
        with torch.no_grad():
            combined = shared
            effective_lambda = 0.0
            if private is not None:
                # In log space, the one-hot vote adds probability only to the nearest label.
                weight = self.lambda_i
                combined = shared + torch.log1p(-weight)
                rows = torch.arange(labels.numel(), device=self.device)
                combined[rows, private] = torch.logaddexp(combined[rows, private], weight.log())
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
                metrics["accuracy_private"] = private.eq(labels).double().mean().item()
        return loss, labels.numel(), metrics
