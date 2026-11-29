"""Command-line entry point for ECG deep-learning training."""

from src.deep_learning.training import train_candidates


def main() -> None:
    train_candidates()


if __name__ == "__main__":
    main()