"""Run the standalone FedAPEN + SMELL experiment with Flower."""

import argparse
from datetime import datetime
from pathlib import Path
import random

import numpy as np
import torch
from flwr.client import ClientApp
from flwr.common import Context, ndarrays_to_parameters
from flwr.server import Server, ServerApp, ServerAppComponents, ServerConfig, SimpleClientManager
from flwr.simulation import run_simulation

from FedAPEN import FedAPEN
from FedAPENDataset import FedAPENDataset, create_federated_dataset
from FedAPENExperiment import get_params
from FedAPENSmellExperiment import FedAPENSmellExperiment
from Model import create_model
from SmellModel import PrivateSmellModel
from plots import plot_history

DATASETS = {
    "fashion-mnist": "zalando-datasets/fashion_mnist",
    "cifar10": "uoft-cs/cifar10",
}
PLOT_DIRECTORY = Path(__file__).resolve().parent / "output" / "graficos"

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    GPUS_PER_CLIENT = 1.0
else:
    DEVICE = torch.device("cpu")
    GPUS_PER_CLIENT = 0.0


class PlottingServer(Server):
    def __init__(self, strategy, plot_directory):
        super().__init__(client_manager=SimpleClientManager(), strategy=strategy)
        self.plot_directory = Path(plot_directory)

    def fit(self, num_rounds, timeout):
        history, elapsed = super().fit(num_rounds=num_rounds, timeout=timeout)
        paths = plot_history(history, self.plot_directory)
        print(f"{len(paths)} gráficos salvos em {self.plot_directory.resolve()}")
        return history, elapsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="FedAPEN + SMELL com 1-NN privado em Fashion-MNIST ou CIFAR-10.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-clients", type=int, default=10, help="total de clientes simulados")
    parser.add_argument("--clients-per-round", type=int, default=10, help="clientes que treinam em cada rodada")
    parser.add_argument("--num-rounds", type=int, default=100, help="número de rodadas federadas")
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
    parser.add_argument("--alpha", type=float, default=0.1, help="concentração da partição Dirichlet")
    parser.add_argument("--validation-fraction", type=float, default=1 / 6, help="fração local reservada ao teste")
    parser.add_argument("--num-workers", type=int, default=0, help="workers de cada DataLoader")
    parser.add_argument("--adaptability-fraction", type=float, default=0.05, help="fração do treino reservada à adaptação do FedAPEN")
    parser.add_argument("--adaptability-epochs", type=int, default=10, help="épocas de aprendizado de lambda no FedAPEN")
    parser.add_argument("--adaptability-learning-rate", type=float, default=0.001, help="learning rate de lambda no FedAPEN")
    parser.add_argument("--lambda-init", type=float, default=0.5, help="peso privado inicial do FedAPEN")
    parser.add_argument("--lr-decay", type=float, default=0.99, help="fator de decaimento do learning rate por rodada")
    args = parser.parse_args(argv)
    if not 1 <= args.clients_per_round <= args.num_clients:
        parser.error("--clients-per-round deve estar entre 1 e --num-clients.")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_apps(args, federated_dataset=None):
    """Build native Flower apps; dataset injection also permits offline tests."""
    dataset_path = DATASETS[args.dataset]
    seed_everything(args.seed)
    torch.set_num_threads(1)
    if federated_dataset is None:
        federated_dataset = create_federated_dataset(
            dataset_path, args.num_clients, args.alpha, args.seed,
        )
    # Load once before Ray workers start, avoiding simultaneous downloads.
    federated_dataset.load_partition(0)

    def client_fn(context: Context):
        cid = int(context.node_config["partition-id"])
        client_seed = args.seed + cid
        seed_everything(client_seed)
        torch.set_num_threads(1)
        dataset = FedAPENDataset(
            federated_dataset.load_partition(cid), dataset_name=args.dataset,
            batch_size=args.batch_size, validation_fraction=args.validation_fraction,
            adaptability_fraction=args.adaptability_fraction, seed=client_seed,
            num_workers=args.num_workers, augment=args.augment,
        )
        shared_model = create_model(args.dataset, args.init)
        private_model = PrivateSmellModel(create_model(args.dataset, args.init, output_size=64))
        return FedAPENSmellExperiment(
            shared_model, private_model, dataset, context.state,
            learning_rate=args.learning_rate, momentum=args.momentum,
            optimizer=args.optimizer, epochs=args.local_epochs,
            adaptability_epochs=args.adaptability_epochs,
            adaptability_learning_rate=args.adaptability_learning_rate,
            lambda_init=args.lambda_init, device=DEVICE, seed=client_seed,
        ).to_client()

    def server_fn(context: Context):
        seed_everything(args.seed)
        model = create_model(args.dataset, args.init)
        initial_parameters = ndarrays_to_parameters(get_params(model))

        strategy = FedAPEN(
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
            on_evaluate_config_fn=lambda server_round: {
                "server_round": server_round,
                "adaptability_epochs": args.adaptability_epochs,
                "adaptability_learning_rate": args.adaptability_learning_rate,
            },
            accept_failures=False,
        )
        plot_directory = PLOT_DIRECTORY / (
            f"{args.dataset}_fedapen-smell_{datetime.now():%Y%m%d_%H%M%S_%f}"
        )
        return ServerAppComponents(
            server=PlottingServer(strategy, plot_directory),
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
