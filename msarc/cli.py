"""Command line entry point.

    python -m msarc run      -c configs/default.yaml
    python -m msarc run      -c configs/default.yaml --from cluster
    python -m msarc run      -c configs/default.yaml --only cluster
    python -m msarc validate -c configs/default.yaml
    python -m msarc run      -c configs/default.yaml --set clustering.ward_minsize.min_cluster_size=30

Steps run in order and each reads what the previous one wrote, so --from lets
you redo the cheap part of a run (re-cluster with a different minimum size,
say) without folding anything again.
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Dict, List

import yaml

from . import analyze, cluster, config as config_mod, distance, fold, msa, represent
from .config import Config, ConfigError

STEPS: List[str] = ['msa', 'represent', 'distance', 'cluster', 'fold', 'analyze']

log = logging.getLogger('msarc')


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------

def step_msa(cfg: Config) -> None:
    msa.build_full_msa(cfg)


def step_represent(cfg: Config) -> None:
    represent.compute(cfg)


def step_distance(cfg: Config) -> None:
    reps, _ = represent.load(cfg)
    distance.save(distance.compute(reps, cfg), cfg)


def step_cluster(cfg: Config) -> None:
    dist = distance.load(cfg)
    _, ids = represent.load(cfg)
    labels = cluster.compute(dist, ids, cfg)
    cluster.write_cluster_fastas(labels, ids, cfg)
    if cfg.clustering.plot_dendrogram:
        try:
            cluster.plot_dendrogram(dist, labels, cfg)
        except Exception as exc:                 # a plot must not sink a run
            log.warning('dendrogram failed: %s', exc)


def step_fold(cfg: Config) -> None:
    if not cfg.folding.enabled:
        log.info('folding disabled, skipping')
        return
    fold.fold_clusters(cfg)
    fold.collect_results(cfg)


def step_analyze(cfg: Config) -> None:
    if not cfg.analysis.enabled:
        log.info('analysis disabled, skipping')
        return
    analyze.run(cfg)


RUNNERS = {
    'msa': step_msa,
    'represent': step_represent,
    'distance': step_distance,
    'cluster': step_cluster,
    'fold': step_fold,
    'analyze': step_analyze,
}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def selected_steps(args) -> List[str]:
    if args.only:
        unknown = [s for s in args.only if s not in STEPS]
        if unknown:
            raise SystemExit(f'unknown step(s): {", ".join(unknown)}. '
                             f'Steps are: {", ".join(STEPS)}')
        return [s for s in STEPS if s in args.only]     # keep pipeline order
    start = STEPS.index(args.start) if args.start else 0
    stop = STEPS.index(args.stop) + 1 if args.stop else len(STEPS)
    if stop <= start:
        raise SystemExit(f'--until {args.stop} comes before --from {args.start}')
    return STEPS[start:stop]


def parse_overrides(items: List[str]) -> Dict[str, object]:
    overrides: Dict[str, object] = {}
    for item in items or []:
        if '=' not in item:
            raise SystemExit(f'--set expects key=value, got {item!r}')
        key, _, raw = item.partition('=')
        try:
            value = yaml.safe_load(raw)          # ints, floats, bools, null, strings
        except yaml.YAMLError:
            value = raw
        overrides[key.strip()] = value
    return overrides


def execute(cfg: Config, steps: List[str]) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.dump(cfg.out_dir / 'config.resolved.yaml')
    log.info('run %r -> %s', cfg.run.name, cfg.out_dir)
    log.info('representation=%s  clustering=%s  min_cluster_size=%s',
             cfg.representation.type, cfg.clustering.method,
             cfg.clustering.min_cluster_size)

    for name in steps:
        log.info('--- %s ---', name)
        RUNNERS[name](cfg)
    log.info('done: %s', ', '.join(steps))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='msarc', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    for name, help_text in (('run', 'run the pipeline'),
                            ('validate', 'check a config file and print it as resolved')):
        p = sub.add_parser(name, help=help_text)
        p.add_argument('-c', '--config', required=True, help='YAML configuration file')
        p.add_argument('--set', dest='overrides', action='append', metavar='KEY=VALUE',
                       help='override a config value, e.g. '
                            '--set clustering.ward_minsize.min_cluster_size=30')
        if name == 'run':
            p.add_argument('--from', dest='start', choices=STEPS,
                           help='start from this step')
            p.add_argument('--until', dest='stop', choices=STEPS,
                           help='stop after this step')
            p.add_argument('--only', nargs='+', metavar='STEP',
                           help='run only these steps')
            p.add_argument('-v', '--verbose', action='store_true',
                           help='debug logging')
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, 'verbose', False) else logging.INFO,
        format='%(asctime)s %(levelname)-7s %(name)s: %(message)s',
        datefmt='%H:%M:%S')

    try:
        cfg = config_mod.load(args.config, parse_overrides(args.overrides))
    except (ConfigError, FileNotFoundError) as exc:
        print(f'configuration error: {exc}', file=sys.stderr)
        return 2

    if args.command == 'validate':
        yaml.safe_dump(cfg.to_dict(), sys.stdout, sort_keys=False)
        print(f'\n{args.config} is valid', file=sys.stderr)
        return 0

    try:
        execute(cfg, selected_steps(args))
    except Exception as exc:
        log.error('%s: %s', type(exc).__name__, exc)
        if getattr(args, 'verbose', False):
            raise
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
