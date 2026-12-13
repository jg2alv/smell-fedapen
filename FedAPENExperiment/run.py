"""Run local Flower/PyTorch image classification experiments."""

import argparse
import logging
from pathlib import Path
import random

import numpy as np
import torch
from flwr.client import ClientApp
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import Server, ServerApp, ServerAppComponents, ServerConfig, SimpleClientManager
from flwr.server.strategy import FedAvg, FedProx
from flwr.simulation import run_simulation

from Dataset import ClientDataset, create_federated_dataset, create_medmnist_federated_dataset
from DatasetConfig import DATASETS
from Experiment import BaselineExperiment, FedAPENExperiment, get_params
from FedAPEN import FedAPEN
from metrics import save_metrics
from Model import create_model
from plots import plot_history
from Smell import FedAPENSmellExperiment, PrivateSmellModel

# PARA IGNORAR OS WARNINGS DE FEATURE UPDATED E DEPRECATION DO FLWR
class IgnoreWarnings(logging.Filter):
    def filter(self, record):
        return record.levelno != logging.WARNING

logging.getLogger("flwr").addFilter(IgnoreWarnings())

METRICS_PATH = Path(__file__).resolve().parent.parent / "output" / "metrics.json"

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    GPUS_PER_CLIENT = 1.0
else:
    DEVICE = torch.device("cpu")
    GPUS_PER_CLIENT = 0.0


class PlottingServer(Server):
    def __init__(self, strategy, plot_directory, *, metrics_path, experiment):
        super().__init__(client_manager=SimpleClientManager(), strategy=strategy)
        self.plot_directory = Path(plot_directory)
        self.metrics_path = Path(metrics_path)
        self.experiment = experiment

    def fit(self, num_rounds, timeout):
        history, elapsed = super().fit(num_rounds=num_rounds, timeout=timeout)
        save_metrics(history, self.metrics_path, self.experiment)
        paths = plot_history(history, self.plot_directory)
        print(f"{len(paths)} gráficos salvos em {self.plot_directory.resolve()}")
        return history, elapsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Simulação federada de classificação de imagens com PyTorch e Flower.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--strategy", choices=("fedavg", "fedprox", "fedapen"), default="fedprox", help="estratégia federada")
    parser.add_argument("--use-smell", action="store_true", help="ativa a personalização local com SMELL e 1-NN")
    parser.add_argument("--num-clients", type=int, default=10, help="total de clientes simulados")
    parser.add_argument("--clients-per-round", type=int, default=10, help="clientes que treinam em cada rodada")
    parser.add_argument("--num-rounds", type=int, default=100, help="número de rodadas federadas")
    parser.add_argument("--mu", type=float, default=0.001, help="coeficiente proximal do FedProx")
    parser.add_argument("--fraction-evaluate", type=float, default=1.0, help="fração de clientes para avaliação local")
    parser.add_argument("--local-epochs", type=int, default=5, help="épocas locais por rodada")
    parser.add_argument("--batch-size", type=int, default=64, help="tamanho do lote")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="taxa de aprendizado do SGD")
    parser.add_argument("--momentum", type=float, default=0.0, help="momentum do SGD")
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd", help="otimizador dos modelos")
    parser.add_argument("--init", choices=("kaiming", "xavier", "none"), default="kaiming", help="inicialização dos pesos")
    parser.add_argument("--seed", type=int, default=42, help="seed dos geradores aleatórios")
    parser.add_argument("--no-augmentation", dest="augment", action="store_false", help="desativa recorte e espelhamento aleatórios")
    parser.add_argument("--dataset", choices=DATASETS, default="fashion-mnist", help="conjunto de imagens")
    parser.add_argument("--num-classes", type=int, help="número de classes; por padrão, é inferido do dataset")
    parser.add_argument("--embedding-dim", type=int, default=64, help="dimensão do embedding privado com SMELL")
    parser.add_argument("--alpha", type=float, default=0.1, help="concentração da partição Dirichlet")
    parser.add_argument("--validation-fraction", type=float, default=1 / 6, help="fração local reservada ao teste")
    parser.add_argument("--num-workers", type=int, default=0, help="workers de cada DataLoader")
    parser.add_argument("--adaptability-fraction", type=float, default=0.05, help="fração do treino reservada para ajustar lambda")
    parser.add_argument("--adaptability-epochs", type=int, default=10, help="épocas de ajuste de lambda")
    parser.add_argument("--adaptability-learning-rate", type=float, default=0.001, help="learning rate de lambda")
    parser.add_argument("--lambda-init", type=float, default=0.5, help="peso privado inicial do ensemble")
    parser.add_argument("--lr-decay", type=float, default=0.99, help="fator de decaimento do learning rate por rodada")
    args = parser.parse_args(argv)
    if not 1 <= args.clients_per_round <= args.num_clients:
        parser.error("--clients-per-round deve estar entre 1 e --num-clients.")
    if args.num_classes is not None and args.num_classes < 2:
        parser.error("--num-classes deve ser pelo menos 2.")
    if args.embedding_dim < 1:
        parser.error("--embedding-dim deve ser pelo menos 1.")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def weighted_average(results):
    """Aggregate scalar client metrics using their number of examples."""
    weighted_sums, example_counts = {}, {}
    for num_examples, metrics in results:
        for key, value in metrics.items():
            weighted_sums[key] = weighted_sums.get(key, 0.0) + num_examples * float(value)
            example_counts[key] = example_counts.get(key, 0) + num_examples
    return {
        key: weighted_sums[key] / example_counts[key]
        for key in sorted(weighted_sums)
    }


def create_apps(args, federated_dataset=None):
    """Build native Flower apps; dataset injection also permits offline tests."""
    spec = DATASETS[args.dataset]
    is_fedapen = args.strategy == "fedapen"
    use_personalization = args.use_smell or is_fedapen
    adaptability_fraction = args.adaptability_fraction if use_personalization else None
    seed_everything(args.seed)
    torch.set_num_threads(1)
    if federated_dataset is None:
        if spec.hub_path is None:
            federated_dataset = create_medmnist_federated_dataset(
                args.dataset, args.num_clients, args.alpha, args.seed,
                validation_fraction=args.validation_fraction,
                adaptability_fraction=adaptability_fraction,
            )
        else:
            federated_dataset = create_federated_dataset(
                spec.hub_path, args.num_clients, args.alpha, args.seed, merge_splits=is_fedapen,
            )
    # Load once before Ray workers start, avoiding simultaneous downloads.
    first_partition = federated_dataset.load_partition(0)
    declared_classes = getattr(first_partition.features["label"], "num_classes", None)
    if args.num_classes is not None and declared_classes is not None and args.num_classes != declared_classes:
        raise ValueError(f"--num-classes deve corresponder às {declared_classes} classes do dataset.")
    num_classes = args.num_classes or declared_classes or spec.num_classes

    def create_classifier():
        return create_model(args.dataset, args.init, output_size=num_classes)

    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        client_seed = args.seed + cid
        seed_everything(client_seed)
        torch.set_num_threads(1)
        partition = federated_dataset.load_partition(cid)
        dataset = ClientDataset(
            partition, dataset_name=args.dataset, batch_size=args.batch_size,
            validation_fraction=args.validation_fraction, seed=client_seed,
            num_workers=args.num_workers, augment=args.augment,
            adaptability_fraction=adaptability_fraction,
            fedapen_preprocessing=is_fedapen, allow_small_adaptability=args.use_smell,
        )
        shared_model = create_classifier()
        client_kwargs = dict(
            learning_rate=args.learning_rate, momentum=args.momentum, optimizer=args.optimizer,
            epochs=args.local_epochs, device=DEVICE, seed=client_seed,
        )
        if not use_personalization:
            return BaselineExperiment(shared_model, dataset, **client_kwargs).to_client()

        if args.use_smell:
            encoder = create_model(args.dataset, args.init, output_size=args.embedding_dim)
            private_model = PrivateSmellModel(encoder, embedding_size=args.embedding_dim)
            client_type = FedAPENSmellExperiment
        else:
            private_model = create_classifier()
            client_type = FedAPENExperiment
        return client_type(
            shared_model, private_model, dataset, context.state,
            adaptability_epochs=args.adaptability_epochs,
            adaptability_learning_rate=args.adaptability_learning_rate, lambda_init=args.lambda_init,
            **client_kwargs,
        ).to_client()

    def server_fn(context: Context):
        seed_everything(args.seed)
        model = create_classifier()
        initial_parameters = ndarrays_to_parameters(get_params(model))

        strategy_kwargs = dict(
            fraction_fit=args.clients_per_round / args.num_clients,
            min_fit_clients=args.clients_per_round,
            min_available_clients=args.num_clients,
            fraction_evaluate=args.fraction_evaluate,
            min_evaluate_clients=1 if args.fraction_evaluate > 0 else 0,
            initial_parameters=initial_parameters,
            on_fit_config_fn=lambda server_round: {
                "server_round": server_round,
                "epochs": args.local_epochs,
                "learning_rate": args.learning_rate * args.lr_decay ** (server_round - 1),
                "momentum": args.momentum,
            },
            accept_failures=False,
        )
        if use_personalization:
            def evaluate_config(server_round):
                return {
                    "server_round": server_round,
                    "adaptability_epochs": args.adaptability_epochs,
                    "adaptability_learning_rate": args.adaptability_learning_rate,
                }
            strategy_kwargs["on_evaluate_config_fn"] = evaluate_config

        if is_fedapen:
            strategy = FedAPEN(**strategy_kwargs)
        else:
            strategy_kwargs.update(
                fit_metrics_aggregation_fn=weighted_average,
                evaluate_metrics_aggregation_fn=weighted_average,
            )
            if args.strategy == "fedprox":
                strategy = FedProx(proximal_mu=args.mu, **strategy_kwargs)
            else:
                strategy = FedAvg(**strategy_kwargs)
        plot_directory = Path("../output/graficos")
        experiment = {
            "dataset": args.dataset,
            "strategy": args.strategy,
            "seed": args.seed,
            "use_smell": args.use_smell,
            "embedding_dim": args.embedding_dim if args.use_smell else None,
        }
        return ServerAppComponents(
            server=PlottingServer(
                strategy, plot_directory, metrics_path=METRICS_PATH, experiment=experiment,
            ),
            config=ServerConfig(num_rounds=args.num_rounds),
        )

    return ClientApp(client_fn=client_fn), ServerApp(server_fn=server_fn)


def main(argv=None):
    args = parse_args(argv)
    client_app, server_app = create_apps(args)
    return run_simulation(
        server_app=server_app, client_app=client_app,
        num_supernodes=args.num_clients,
        backend_config={
            "client_resources": {
                "num_cpus": 1,
                "num_gpus": GPUS_PER_CLIENT,
            },
            "init_args": {"include_dashboard": False},
        },
    )


if __name__ == "__main__":
    main()
