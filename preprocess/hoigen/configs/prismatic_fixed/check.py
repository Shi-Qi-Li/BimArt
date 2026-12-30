"""Preflight the prismatic fixed-budget configs and sampler in bimart_env."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from utils import yaml_util
from utils.step_training import train_loader
from preprocess.hoigen.prismatic_balanced_stats import pool


class Windows:
    def __init__(self, p, a):
        self.mix = {"hoi_gen": p, "arctic": a}
        self.hoigen_file_count = 2
        self.indices = [{"file_idx": i % 2} for i in range(p)] + [{"file_idx": 2} for _ in range(a)]
        np.random.default_rng(90).shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return i


def test_sampler():
    ds = Windows(313, 713)
    cfg = dict(max_train_steps=60, num_epochs=4, balance_sources=True)
    loader = train_loader(ds, cfg, 200, 0)
    batches = [list(map(int, batch)) for _ in range(4) for batch in loader]
    assert len(batches) == 60
    counts = np.bincount(np.array(batches).ravel())
    for src, size in [(True, 313), (False, 713)]:
        ids = {i for i, row in enumerate(ds.indices) if (row["file_idx"] < 2) == src}
        assert len(ids) == size
        assert all(sum(i in ids for i in b) == 100 for b in batches)
        assert np.ptp(counts[list(ids)]) <= 1
    rep = train_loader(ds, cfg, 200, 0)
    assert [b for _ in range(4) for b in rep.batch_sampler] == batches
    for drop in (True, False):
        assert len(train_loader(ds, {}, 200, 0, drop_last=drop)) == (5 if drop else 6)


def test_stats():
    a = np.arange(28).reshape(4, 7)
    p = -np.arange(14).reshape(2, 7)
    stats = lambda x: dict(mean=x.mean(0), std=x.std(0))
    target = stats(np.vstack((a, p, p)))
    for single, weight in ((p, .75), (a, 1.5)):
        mean, std = pool(stats(np.vstack((a, p))), stats(single), weight)
        np.testing.assert_allclose(mean, target['mean'])
        np.testing.assert_allclose(std, target['std'])
    root = Path('data/prismatic_split')
    check_moments(root/'mixed', root/'hoigen', root/'balanced')
    hinge = Path('data/hoigen_arctic_mixed_original')
    check_moments(hinge, Path('data/hoigen_processed_data_arctic_original'), hinge/'balanced')


def check_moments(mixed, single, balanced):
    info = json.loads((balanced/'norm_stats_info.json').read_text())
    w = info['input_weights']['mixed']
    assert np.isclose(w * info['train_windows_by_source']['arctic'] / info['train_windows'], .5)
    for kind in ('contact','motion'):
        m, p, b = [pickle.loads((d/(kind+'_norm_stats.pkl')).read_bytes()) for d in (mixed, single, balanced)]
        for k in b:
            first, second = [(w*func(m[k]) + (1-w)*func(p[k])) for func in
                             (lambda v:v['mean'].astype(float),
                              lambda v:v['std'].astype(float)**2 + v['mean'].astype(float)**2)]
            var = second-first**2
            if 'global_states' in k:
                var[...,3:6] = var[...,3:6].mean()
            np.testing.assert_allclose(b[k]['mean'], first, atol=1e-6)
            np.testing.assert_allclose(b[k]['std'], np.sqrt(var), atol=1e-6)


def test_configs():
    from preprocess.hoigen.configs.prismatic_fixed.run import TRAIN_SUFFIX
    paths = sorted(HERE.glob("train_*.yaml"))
    assert {p.name for p in paths} == {
        f"train_{kind}_{setting}.yaml" for kind in ("contact", "motion") for setting in TRAIN_SUFFIX
    }
    for path in paths:
        with redirect_stdout(io.StringIO()):
            cfg = yaml_util.load_yaml(path)
        train = cfg.get('train', cfg)
        data = cfg.get('data', cfg)
        mixed = 'mixed' in path.name
        motion = 'motion' in path.name
        assert train['max_train_steps'] == (151400 if motion else 151200)
        assert train.get('balance_sources', False) == mixed and not train['load_pretrained']
        assert Path(data['stat_dict_path']).exists()
        if mixed:
            assert '/balanced/' in data['stat_dict_path']
        if 'hinge' in path.name:
            assert data['base_dir'] == 'data/hoigen_processed_data_arctic_original'
            assert data['arctic_base_dir'] == 'data/arctic_processed_data'
            assert not data.get('hoigen_split') and not data.get('arctic_kinds')
        if 'prismatic' in path.name:
            split = json.loads(Path(data['hoigen_split']).read_text())
            assert len(split['train']) == 157 and len(split['test']) == 50
            assert not set(split['train']).intersection(split['test'])
        bs = train['train_batch_size' if motion else 'batch_size']
        hoigen_windows = 292548 if 'hinge' in path.name else 31450
        ds = Windows(hoigen_windows,119905) if mixed else range(31450 if 'prismatic' in path.name else 119905)
        loader = train_loader(ds, train, bs, 0)
        assert len(loader)*train['num_epochs'] == train['max_train_steps']
        assert bs==len(next(iter(loader)))==200
        print(path.name, train['max_train_steps'], data['stat_dict_path'])


if __name__=='__main__':
    test_sampler()
    test_stats()
    test_configs()
    print("Sampler, normalization and configuration checks passed.")
