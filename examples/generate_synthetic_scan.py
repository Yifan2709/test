#!/usr/bin/env python3
"""Make artificial, dimensionless controls for offline software validation only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--rows', type=int, default=400)
    parser.add_argument('--scenario', choices=['signal', 'noise', 'confounded'], default='signal')
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'analysis_config.json'))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    names = [p['name'] for p in config['parameters']]
    if len(names) != 8 or args.rows < 1:
        raise ValueError('Synthetic demonstration requires eight parameter columns and positive rows.')
    out = Path(args.output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty output directory.')
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config['seed'])
    X = rng.uniform(0, 1, (args.rows, 8))
    if args.scenario == 'confounded':
        X[:, 1] = X[:, 0]
    for i in range(20, args.rows, 20):
        X[i] = X[i - 1]
    rows = []
    for i, x in enumerate(X):
        z = 2*x - 1
        if args.scenario == 'noise':
            retention, purity = .7, .6
            fisher = rng.uniform(1, 2)
        else:
            retention = np.clip(.72 + .14*z[0] - .10*z[1]**2 + .06*np.sin(np.pi*z[2]), .05, .95)
            purity = np.clip(.62 + .17*z[3] - .12*z[4] + .14*z[0]*z[1], .05, .95)
            fisher = max(.1, 2 + .7*z[3] + .5*z[0]*z[1] + rng.normal(0, .1))
        n = int(rng.integers(300, 701))
        good, dark, lost = map(int, rng.multinomial(n, [retention*purity, retention*(1-purity), 1-retention]))
        row = dict(zip(names, map(float, x)))
        row.update(dataset_dir=str(out / f'SYNTHETIC_acquisition_{i:04d}'),
                   batch_id=f'SYNTHETIC_batch_{i // max(1, args.rows // 4)}',
                   timing_version='SYNTHETIC_ONLY', status='completed',
                   initial_count=n, good_count=good, f1_like_count=dark, lost_count=lost,
                   S_good=good/n, loss_rate=lost/n, depump_rate=dark/n,
                   S_purity=good/(good+dark) if good+dark else '', S_fisher=fisher)
        rows.append(row)
    with (out/'scan_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'SYNTHETIC_ONLY.json').write_text(json.dumps({
        'description': 'Entirely artificial software test; all eight controls are dimensionless and have no experimental meaning.',
        'scenario': args.scenario, 'rows': args.rows, 'seed': config['seed'],
        'signal': 'retention(z0,z1^2,sin(pi*z2)); purity(z3,z4,z0*z1); fisher(z3,z0*z1)',
        'noise': 'constant probabilities, independent random fisher',
        'confounded': 'signal with x1=x0; those two effects cannot be isolated',
    }, indent=2), encoding='utf-8')
    print(out/'scan_summary.csv')


if __name__ == '__main__':
    main()
