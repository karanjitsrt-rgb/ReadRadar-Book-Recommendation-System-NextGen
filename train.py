"""Train the model:  python train.py"""
import json

from readradar.pipeline import run_pipeline

if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
