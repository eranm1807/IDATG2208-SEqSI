import argparse
import glob
import json
import os
import numpy as np
from scipy import stats


def load(run_dir):
    runs = {}
    for p in glob.glob(os.path.join(run_dir, '*cps2_bn-none_*.json')):
        with open(p) as f:
            r = json.load(f)
        c = r['config']
        runs[(c['dataset'], c['variant'], c['aug'], c['preproc'], c['seed'])] = r
    return runs


def clip_acc(r, b):
    return next(a['acc'] for a in r['affine'] if a['kind'] == 'brightness' and a['clip'] and abs(a['value'] - b) < 1e-9)


def clip_mean(r):
    return np.mean([a['acc'] for a in r['affine'] if a['clip']])


def ramp_worst(r):
    return min(s['acc'] for s in r['spatial'])


def paired(x):
    x = 100 * np.asarray(x)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f'{x.mean():+.2f} +- {h:.2f} pp, p={stats.ttest_1samp(x, 0).pvalue:.4f}'


def main(run_dir):
    R = load(run_dir)
    g = lambda ds, v, i, aug='none': R[(ds, v, aug, 'none', i)]
    seeds = range(5)
    for ds in ['cifar10', 'fashionmnist']:
        s = [g(ds, 'seqsi', i) for i in seeds]
        st = [g(ds, 'standard', i) for i in seeds]
        clean = 100 * np.mean([r['clean']['acc'] for r in s])
        pm4 = 100 * np.mean([(clip_acc(r, -0.4) + clip_acc(r, 0.4)) / 2 for r in s])
        ramp = 100 * np.mean([ramp_worst(r) for r in s])
        print(f'\n{ds}')
        print(f'  SEqSI clean {clean:.1f}')
        print(f'  SEqSI clipped b=+-0.4 (mean) {pm4:.1f}, loss {clean - pm4:.1f} pp')
        print(f'  SEqSI clipped b=-0.8 {100 * np.mean([clip_acc(r, -0.8) for r in s]):.1f}')
        print(f'  SEqSI clipped b=+0.8 {100 * np.mean([clip_acc(r, 0.8) for r in s]):.1f}')
        print(f'  SEqSI ramp worst {ramp:.1f}, loss {clean - ramp:.1f} pp')
        print(f'  Standard clipped b=-0.8 {100 * np.mean([clip_acc(r, -0.8) for r in st]):.1f}')
        inter = [(clip_mean(g(ds, 'seqsi', i)) - clip_mean(g(ds, 'si', i))) - (clip_mean(g(ds, 'seq', i)) - clip_mean(g(ds, 'standard', i))) for i in seeds]
        print(f'  interaction (SEqSI-SI)-(SEq-Standard), clipped mean: {paired(inter)}')
        d = [clip_mean(g(ds, 'seqsi', i, 'photometric')) - clip_mean(g(ds, 'standard', i, 'photometric')) for i in seeds]
        print(f'  SEqSI + aug. vs Standard + aug., clipped mean: {paired(d)}')
    failed = []
    for p in sorted(glob.glob(os.path.join(run_dir, '*.json'))):
        with open(p) as f:
            if json.load(f)['temperature']['t_norm'] < 1e-2:
                failed.append(os.path.basename(p))
    print(f'\nfailed temperature fits: {len(failed)}')
    for name in failed:
        print(f'  {name}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results/runs')
    main(ap.parse_args().runs)
    