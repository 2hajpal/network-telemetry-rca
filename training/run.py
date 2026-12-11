"""Train or evaluate the four neural RCA models."""
import argparse
from pathlib import Path

import torch

from fitting import evaluate_rca, save_json, train_rca
from model import MATCHED_VARIANTS, SiteRca
from site51_training_data import SiteData


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'evaluate'))
    parser.add_argument('--dataset', type=Path, default=Path('dataset'))
    parser.add_argument('--checkpoints', type=Path, default=Path('checkpoints'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch', type=int, default=48)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data = SiteData(args.dataset, 'raw_kpi', exclude_packet_corruption=True, omit_port_state=True, history=15)
    results = {}
    for variant in MATCHED_VARIANTS:
        torch.manual_seed(71)
        model = SiteRca(data, variant, candidate_ports=True)
        if args.action == 'train':
            torch.manual_seed(71)
            train_rca(model, data, args, args.output / 'epochs.jsonl', objective='joint')
            torch.save(dict(model_state=model.state_dict(), variant=variant, classes=data.classes,
                            index=data.index, history=model.history, inputs=data.input_defs,
                            input_stats={k: list(map(torch.from_numpy, v)) for k, v in data.input_stats.items()}),
                       args.output / (variant + '.pt'))
        else:
            saved = torch.load(args.checkpoints / (variant + '.pt'), weights_only=True, map_location='cpu')
            for field in ('link_ids', 'edge_ids', 'node_ids'):
                if saved['index'][field] != data.index[field]:
                    raise ValueError(f'Checkpoint uses a different {field} ordering')
            if saved['variant'] != variant or saved['classes'] != data.classes:
                raise ValueError('Checkpoint architecture or class mismatch')
            for group, values in data.input_stats.items():
                for actual, expected in zip(values, saved['input_stats'][group], strict=True):
                    torch.testing.assert_close(torch.from_numpy(actual), expected)
            model.load_state_dict(saved['model_state'])
        results[variant], _ = evaluate_rca(model, data, data.rca_parts['test'], args.batch)
        print(variant, results[variant]['joint_macro_f1'], flush=True)
    save_json(args.output / 'metrics.json', results)


if __name__ == '__main__':
    main()
