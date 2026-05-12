import argparse
import json
from pathlib import Path

from parcel_optimizer import run_parcel_optimizer

DEFAULT_CONTAINER_TYPES = {
    "Small": {"capacity": 400000, "cost": 2, "max_count": 5},
    "Medium": {"capacity": 600000, "cost": 4, "max_count": 2},
    "Large": {"capacity": 800000, "cost": 6, "max_count": 3},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run parcel detection and container optimization.")
    parser.add_argument("image", help="Path to the parcel image.")
    parser.add_argument("--containers", help="Optional JSON file with container types.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--min-area", type=int, default=8000)
    return parser.parse_args()


def load_container_types(config_path: str | None):
    if not config_path:
        return DEFAULT_CONTAINER_TYPES

    with Path(config_path).open() as file:
        return json.load(file)


def main():
    args = parse_args()
    container_types = load_container_types(args.containers)
    result = run_parcel_optimizer(
        image_path=args.image,
        container_types=container_types,
        output_dir=args.output_dir,
        min_area=args.min_area,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
