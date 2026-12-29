"""Run the Marketing Campaign Uplift project from the repository root."""
import argparse
from src.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild all outputs.")
    args = parser.parse_args()
    run_pipeline(force=args.force)
