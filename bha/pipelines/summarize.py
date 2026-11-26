"""Aggregate per-cell results into the reported means.

Retrieval: subjects are averaged within each training seed, then the seed means
are averaged; the standard deviation is taken over the seed means.  Raw and
CSLS (k = 2) Top-1/Top-5 are read from ``evaluation/default_metrics.json``.
Reconstruction: the eight image metrics are read from
``reconstruction_metrics.json`` of every subject and aggregated the same way.

``nsd-retrieval``: 300-way / 1000-way image and brain retrieval of every evaluated
subject (``three_stage/evaluation/nsd_retrieval_metrics.json``); ``--cells`` selects
cell roots below ``--root`` (MindEye2 protocol: ``--root <...>/nsd-mindeye2 --cells
'ft_*'``).  ``tvsd-retrieval``: 100-way Top-1/Top-5 of the Stage-1 output, the shared
and gated readouts and every single teacher branch of the final model.
"""
import argparse
import json
from pathlib import Path
import statistics


def aggregate(per_seed):
    """per_seed: {seed: {subject: {metric: value}}} -> summary dict."""
    seed_means = {}
    for seed, subjects in sorted(per_seed.items()):
        names = sorted({name for values in subjects.values() for name in values})
        seed_means[seed] = {name: statistics.fmean(v[name] for v in subjects.values() if name in v)
                            for name in names}
    names = sorted({name for values in seed_means.values() for name in values})
    overall = {name: dict(
        mean=statistics.fmean(values[name] for values in seed_means.values()),
        std_over_seeds=(statistics.stdev(values[name] for values in seed_means.values())
                        if len(seed_means) > 1 else None))
        for name in names}
    return dict(seeds=sorted(seed_means), subjects={seed: sorted(per_seed[seed]) for seed in sorted(per_seed)},
                seed_means=seed_means, overall=overall)


def numeric_leaves(value, prefix=''):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from numeric_leaves(item, f'{prefix}{key}.' if isinstance(item, dict) else f'{prefix}{key}')
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix, float(value)


def retrieval(root, protocol, scorings):
    per_seed = {}
    for path in sorted(Path(root).glob(f'seed*/{protocol}/*/evaluation/default_metrics.json')):
        seed, subject = path.parts[-5], path.parts[-3]
        metrics = json.loads(path.read_text())['metrics']
        per_seed.setdefault(seed, {})[subject] = {
            f'{scoring}/{name}': value for scoring in scorings for name, value in metrics[scoring].items()}
    return per_seed


def nsd_retrieval(root, cells):
    """{seed: {'<cell root>/<subject>': {'<readout>/<metric>': value}}} for NSD."""
    per_seed = {}
    pattern = 'seed*/within/*/three_stage/evaluation/nsd_retrieval_metrics.json'
    for base in sorted(Path(root).glob(cells)) if cells else [Path(root)]:
        for path in sorted(base.glob(pattern)):
            table = json.loads(path.read_text())['table']
            for readout, subjects in table.items():
                for subject, values in subjects.items():
                    if subject != 'mean':
                        per_seed.setdefault(path.parts[-6], {}).setdefault(
                            f'{base.name}/{subject}', {}).update(
                            {f'{readout}/{name}': value for name, value in values.items()})
    return per_seed


def tvsd_retrieval(root):
    """{seed: {subject: {'<readout>/<scoring>/<metric>': value}}} for TVSD (fractions)."""
    import csv

    per_seed = {}
    for path in sorted(Path(root).glob('seed*/within/*/three_stage/grouped/metrics_best_raw_top1.json')):
        cell = path.parents[2]
        values = per_seed.setdefault(path.parts[-6], {}).setdefault(cell.name, {})
        for stage in ('anchor', 'grouped'):
            metrics = json.loads((cell / 'three_stage' / stage / 'metrics_best_raw_top1.json').read_text())
            readouts = {f'{stage}_shared': metrics['experts']['shared_fusion'], f'{stage}_gated': metrics['fused']}
            if stage == 'grouped':
                readouts.update({f'grouped_{name}': value for name, value in metrics['experts'].items()
                                 if name != 'shared_fusion'})
            for readout, scorings in readouts.items():
                values.update({f'{readout}/{scoring}/{name}': value
                               for scoring, entries in scorings.items() for name, value in entries.items()})
        for table in sorted((cell / 'three_stage/evaluation/stage1/raw').glob('retrieval_metrics_*.csv')):
            with table.open() as handle:
                for row in csv.DictReader(handle, delimiter='\t'):
                    if row['k'] in ('1', '5'):
                        values[f"stage1_fused/raw/eeg_to_image_top{row['k']}"] = float(row['eeg_to_image'])
                        values[f"stage1_fused/raw/image_to_eeg_top{row['k']}"] = float(row['image_to_eeg'])
    return per_seed


def reconstruction(root, pattern):
    per_seed = {}
    for path in sorted(Path(root).glob(f'seed*/*/{pattern}')):
        relative = path.relative_to(root).parts
        payload = json.loads(path.read_text())
        per_seed.setdefault(relative[0], {})[relative[1]] = dict(numeric_leaves(payload.get('metrics', payload)))
    return per_seed


def main(argv=None):
    parser = argparse.ArgumentParser(prog='bha summarize', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kind', choices=('retrieval', 'reconstruction', 'nsd-retrieval', 'tvsd-retrieval'))
    parser.add_argument('--cells', default=None,
                        help="nsd-retrieval: glob of cell roots below --root, e.g. 'ft_*'.")
    parser.add_argument('--root', type=Path, required=True,
                        help='Output root of `bha run-retrieval` / `bha run-reconstruction`.')
    parser.add_argument('--protocol', choices=('within', 'loso'), default='within')
    parser.add_argument('--scoring', nargs='+', default=['raw', 'csls2'])
    parser.add_argument('--metrics-file', default='reconstruction/pyramid/evaluation/reconstruction_metrics.json',
                        help='Reconstruction metrics relative to <root>/seed*/<subject>/ '
                             '(THINGS-MEG: reconstruction/evaluation/reconstruction_metrics.json).')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.kind == 'nsd-retrieval':
        per_seed = nsd_retrieval(args.root, args.cells)
    elif args.kind == 'tvsd-retrieval':
        per_seed = tvsd_retrieval(args.root)
    else:
        per_seed = (retrieval(args.root, args.protocol, args.scoring) if args.kind == 'retrieval'
                    else reconstruction(args.root, args.metrics_file))
    if not per_seed:
        raise SystemExit(f'No completed evaluations below {args.root}')
    summary = aggregate(per_seed)
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
