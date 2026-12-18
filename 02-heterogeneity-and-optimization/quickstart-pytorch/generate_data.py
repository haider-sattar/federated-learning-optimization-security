from pathlib import Path
import shutil
import tomli

from pytorchexample.data import generate_distributed_datasets


def main() -> None:
    """Read config from pyproject.toml and generate one dataset file per client."""

    config = tomli.loads(Path("pyproject.toml").read_text())
    app_config = config["tool"]["flwr"]["app"]["config"]

    num_clients = int(app_config["num-clients"])
    alpha = float(app_config["alpha-dirichlet"])
    data_dir = Path(str(app_config["data-dir"]))

    max_attempts = 20

    for attempt in range(1, max_attempts + 1):
        print(f"Generating data attempt {attempt}/{max_attempts} for alpha={alpha}")

        if data_dir.exists():
            shutil.rmtree(data_dir)

        try:
            generate_distributed_datasets(
                k=num_clients,
                alpha=alpha,
                save_dir=str(data_dir),
            )
            print("Data generation successful.")
            return

        except RuntimeError as error:
            print(f"Data generation failed: {error}")

    raise RuntimeError(
        f"Could not generate non-empty client datasets after {max_attempts} attempts."
    )


if __name__ == "__main__":
    main()