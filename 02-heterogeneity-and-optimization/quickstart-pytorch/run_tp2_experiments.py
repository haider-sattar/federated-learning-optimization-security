from pathlib import Path
import shutil
import subprocess
import time


PROJECT_ROOT = Path("/home/haider/dfl-labs/tp2/quickstart-pytorch")
PYPROJECT = PROJECT_ROOT / "pyproject.toml"
RESULTS_DIR = PROJECT_ROOT / "results"

ALPHAS = {
    "100": "alpha100",
    "1": "alpha1",
    "0.01": "alpha001",
}

ALGORITHMS = ["fedavg", "fedprox", "scaffold"]


def replace_config(key: str, value: str) -> None:
    text = PYPROJECT.read_text()

    lines = []
    for line in text.splitlines():
        if line.strip().startswith(f"{key} ="):
            if value in ["fedavg", "fedprox", "scaffold", "fedsgd", "sgd", "adam"]:
                lines.append(f'{key} = "{value}"')
            else:
                lines.append(f"{key} = {value}")
        else:
            lines.append(line)

    PYPROJECT.write_text("\n".join(lines) + "\n")


def clean_flower_cache() -> None:
    subprocess.run(
        "ray stop --force || true",
        shell=True,
        cwd=PROJECT_ROOT,
    )
    subprocess.run(
        "rm -rf ~/.flwr/apps/flwrlabs.quickstart-pytorch*",
        shell=True,
        cwd=PROJECT_ROOT,
    )


def regenerate_data() -> None:
    data_dir = PROJECT_ROOT / "data"

    if data_dir.exists():
        shutil.rmtree(data_dir)

    subprocess.run(
        ["python3", "generate_data.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def run_flower() -> Path:
    start_time = time.time()

    result = subprocess.run(
        ["flwr", "run", ".", "--stream"],
        cwd=PROJECT_ROOT,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Flower failed with exit code {result.returncode}"
        )

    candidates = [
        p for p in RESULTS_DIR.glob("*.json")
        if p.stat().st_mtime >= start_time
    ]

    if not candidates:
        raise RuntimeError("No new result JSON was created.")

    return max(candidates, key=lambda p: p.stat().st_mtime)


def move_result(result_file: Path, algorithm: str, alpha_name: str) -> None:
    target_dir = RESULTS_DIR / "tp2" / algorithm
    target_dir.mkdir(parents=True, exist_ok=True)

    target_file = target_dir / f"{algorithm}_{alpha_name}.json"

    if target_file.exists():
        backup = target_file.with_suffix(f".backup_{int(time.time())}.json")
        target_file.rename(backup)

    shutil.move(str(result_file), str(target_file))
    print(f"Saved: {target_file}")


def main() -> None:
    replace_config("num-server-rounds", "20")
    replace_config("client-optimizer", "sgd")

    for alpha_value, alpha_name in ALPHAS.items():
        print(f"\n==============================")
        print(f"Preparing data for alpha={alpha_value}")
        print(f"==============================")

        replace_config("alpha-dirichlet", alpha_value)

        # Check if all 3 results for this alpha already exist.
        alpha_complete = True
        for algorithm in ALGORITHMS:
            target_file = (
                RESULTS_DIR / "tp2" / algorithm / f"{algorithm}_{alpha_name}.json"
            )
            if not target_file.exists():
                alpha_complete = False

        if alpha_complete:
            print(f"Skipping alpha={alpha_value}, all results already exist.")
            continue

        # Regenerate data once per alpha.
        regenerate_data()

        for algorithm in ALGORITHMS:
            target_file = (
                RESULTS_DIR / "tp2" / algorithm / f"{algorithm}_{alpha_name}.json"
            )

            if target_file.exists():
                print(f"Skipping existing result: {target_file}")
                continue

            print(f"\n==============================")
            print(f"Running {algorithm} with alpha={alpha_value}")
            print(f"==============================")

            replace_config("client-algorithm", algorithm)
            clean_flower_cache()

            result_file = run_flower()
            move_result(result_file, algorithm, alpha_name)

    print("\nAll TP2 experiments completed.")
    
if __name__ == "__main__":
    main()
