import argparse
from pathlib import Path
import pandas as pd

try:
    from . import brain
except Exception:
    import brain  # type: ignore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_id', required=True)
    parser.add_argument('--mode', choices=['edge','fast','deep'], required=True)
    args = parser.parse_args()

    flags = {
        'edge': dict(edge_mode=True, fast_mode=True),
        'fast': dict(edge_mode=False, fast_mode=True),
        'deep': dict(edge_mode=False, fast_mode=False),
    }[args.mode]

    data_dir = Path(__file__).parent / 'data'
    train_csv = data_dir / 'train.csv'
    df = pd.read_csv(train_csv)
    brain.train(df, saved_model_id=args.model_id, fast_mode=flags['fast_mode'], edge_mode=flags['edge_mode'])


if __name__ == '__main__':
    main()

