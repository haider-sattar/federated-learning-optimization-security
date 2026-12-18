from pathlib import Path
import tomli

from pytorchexample.data import generate_distributed_datasets


def main() -> None:
    """Read config from pyproject.toml and generate one dataset file per client."""

    config = tomli.loads(Path("pyproject.toml").read_text())
    app_config = config["tool"]["flwr"]["app"]["config"]

    num_clients = int(app_config["num-clients"])
    alpha = float(app_config["alpha-dirichlet"])
    data_dir = str(app_config["data-dir"])

    generate_distributed_datasets(
        k=num_clients,
        alpha=alpha,
        save_dir=data_dir,
    )


if __name__ == "__main__":
    main()
