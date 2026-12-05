import argparse
import itertools
import os
import time
import torch
import seqsi_lib as L
BASE = dict(dataset='cifar10', variant='standard', seed=0, epochs=30, convs_per_stage=2, bn='none', preproc='none', aug='none')
DATASETS = ['cifar10', 'fashionmnist']
SEEDS5 = list(range(5))
SEEDS3 = list(range(3))

def grid(**kw):
    keys = list(kw)
    return [dict(BASE, **dict(zip(keys, vals))) for vals in itertools.product(*(kw[k] for k in keys))]
GROUPS = {'E': grid(dataset=['cifar10'], variant=['standard', 'seqsi'], seed=[0]), 'D_main': grid(dataset=DATASETS, variant=['standard', 'seqsi'], seed=SEEDS5), 'D_depth': grid(dataset=DATASETS, variant=['standard', 'seqsi'], convs_per_stage=[1, 3], seed=SEEDS3), 'D_bn': grid(dataset=DATASETS, variant=['standard', 'seqsi'], bn=['standard', 'scale'], seed=SEEDS3), 'B': grid(dataset=DATASETS, variant=['standard'], aug=['photometric'], seed=SEEDS5) + grid(dataset=DATASETS, variant=['standard'], preproc=['standardize'], seed=SEEDS5), 'A': grid(dataset=DATASETS, variant=['seqsi'], aug=['photometric'], seed=SEEDS5) + grid(dataset=DATASETS, variant=['seq', 'si'], seed=SEEDS5)}
ORDER = ['E', 'D_main', 'D_depth', 'D_bn', 'B', 'A']
CIFAR10C_GROUPS = {'D_main', 'B', 'A'}

def run_name(cfg):
    return f"{cfg['dataset']}_{cfg['variant']}_cps{cfg['convs_per_stage']}_bn-{cfg['bn']}_pre-{cfg['preproc']}_aug-{cfg['aug']}_s{cfg['seed']}"

def unique_configs(groups):
    order, info = ([], {})
    for g in groups:
        for cfg in GROUPS[g]:
            name = run_name(cfg)
            if name not in info:
                order.append(name)
                info[name] = [g, cfg, False]
            if g in CIFAR10C_GROUPS:
                info[name][2] = True
    return [tuple(info[n]) for n in order]
_DATA = {}

def get_data(dataset, root, device):
    if dataset not in _DATA:
        _DATA.clear()
        _DATA[dataset] = L.load_data(dataset, root=root, device=device)
    return _DATA[dataset]

def _build(cfg):
    in_ch = L.DATASETS[cfg['dataset']]['in_ch']
    return L.build_model(cfg['variant'], in_ch, convs_per_stage=cfg['convs_per_stage'], bn=cfg['bn'], preproc=cfg['preproc'])

def needs_cifar10c(cfg, out_dir):
    path = os.path.join(out_dir, 'runs', run_name(cfg) + '.json')
    if cfg['dataset'] != 'cifar10' or not os.path.exists(path):
        return False
    with open(path) as f:
        return 'cifar10c' not in L.json.load(f)

def add_cifar10c(cfg, out_dir, device, cifar10c_dir):
    name = run_name(cfg)
    path = os.path.join(out_dir, 'runs', name + '.json')
    ckpt = os.path.join(out_dir, 'checkpoints', name + '.pt')
    if not os.path.exists(ckpt):
        return 'no checkpoint, skipping CIFAR-10-C'
    with open(path) as f:
        res = L.json.load(f)
    model = _build(cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    t = res['temperature']
    res['cifar10c'] = L.evaluate_cifar10c(model, cifar10c_dir, device, t['t_raw'], t['t_norm'])
    L.save_json(res, path)
    return 'added CIFAR-10-C'

def run_one(cfg, out_dir, data_root, device, cifar10c_dir=None, save_ckpt=True):
    name = run_name(cfg)
    path = os.path.join(out_dir, 'runs', name + '.json')
    if os.path.exists(path):
        return 'skipped'
    data = get_data(cfg['dataset'], data_root, device)
    L.set_seed(cfg['seed'])
    model = _build(cfg)
    aug = L.photometric_augment if cfg['aug'] == 'photometric' else None
    t0 = time.time()
    hist = L.train_model(model, data, cfg['dataset'], epochs=cfg['epochs'], seed=cfg['seed'], device=device, augment_fn=aug)
    train_time = time.time() - t0
    t1 = time.time()
    ev = L.evaluate_model(model, data, cifar10c_dir=cifar10c_dir)
    eval_time = time.time() - t1
    res = dict(name=name, config=cfg, params=L.count_params(model), gpu=L.gpu_info(), train_time_s=train_time, eval_time_s=eval_time, history=hist, **ev)
    L.save_json(res, path)
    if save_ckpt:
        os.makedirs(os.path.join(out_dir, 'checkpoints'), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(out_dir, 'checkpoints', name + '.pt'))
    return f"clean acc {ev['clean']['acc']:.4f} | inv.err {ev['invariance']['max_rel_err']:.1e} | {train_time / 60:.1f}+{eval_time / 60:.1f} min"

def run_groups(groups, out_dir='results', data_root='./data', device=None, use_cifar10c=True, save_ckpt=True):
    if groups == ['all'] or groups == 'all':
        groups = ORDER
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    todo = unique_configs(groups)
    done = [c for _, c, _ in todo if os.path.exists(os.path.join(out_dir, 'runs', run_name(c) + '.json'))]
    print(f'{len(todo)} runs in {groups}: {len(done)} done, {len(todo) - len(done)} left. Device: {L.gpu_info()}')
    c10c = None
    if use_cifar10c and any((w and c['dataset'] == 'cifar10' for _, c, w in todo)):
        c10c = L.download_cifar10c(data_root)
    t_start = time.time()
    for i, (g, cfg, wants_c10c) in enumerate(todo, start=1):
        name = run_name(cfg)
        if os.path.exists(os.path.join(out_dir, 'runs', name + '.json')):
            if c10c is not None and wants_c10c and needs_cifar10c(cfg, out_dir):
                print(f'[{i}/{len(todo)}] {name}: {add_cifar10c(cfg, out_dir, device, c10c)}')
            continue
        print(f'[{i}/{len(todo)}] {g}: {name}')
        msg = run_one(cfg, out_dir, data_root, device, cifar10c_dir=c10c if wants_c10c else None, save_ckpt=save_ckpt)
        print(f'   -> {msg}   (total {(time.time() - t_start) / 60:.0f} min)')
    print('Done.')
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=['all'], help=f"one or more of {ORDER}, or 'all'")
    ap.add_argument('--out', default='results')
    ap.add_argument('--data', default='./data')
    ap.add_argument('--no-cifar10c', action='store_true')
    ap.add_argument('--no-ckpt', action='store_true')
    a = ap.parse_args()
    run_groups(a.groups, out_dir=a.out, data_root=a.data, use_cifar10c=not a.no_cifar10c, save_ckpt=not a.no_ckpt)
    