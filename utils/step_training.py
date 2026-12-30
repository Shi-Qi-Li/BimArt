"""Full training batches from shuffled window pools, with an optional fixed update budget."""
import numpy as np
from torch.utils.data import DataLoader


def _cycle(pool, size, seed):
    """Finish each permutation before starting another, including at logging boundaries."""
    rng = np.random.default_rng(seed)
    remaining = pool[:0]
    while True:
        if len(remaining) < size:
            remaining = np.concatenate((remaining, rng.permutation(pool)))
        yield remaining[:size]
        remaining = remaining[size:]


class WindowBatchSampler:
    def __init__(self, dataset, batch_size, steps, balanced=False, seed=0):
        if balanced:
            # Mixed datasets shuffle their indices after concatenating the underlying files.
            is_hoigen = np.array([x["file_idx"] < dataset.hoigen_file_count for x in dataset.indices])
            pools = [np.flatnonzero(is_hoigen), np.flatnonzero(~is_hoigen)]
            if [len(p) for p in pools] != [dataset.mix["hoi_gen"], dataset.mix["arctic"]]:
                raise ValueError("Window counts do not match the two source datasets")
        else:
            pools = [np.arange(len(dataset))]
        per_source, remainder = divmod(batch_size, len(pools))
        if remainder or per_source < 1 or min(map(len, pools)) < per_source or steps < 1:
            raise ValueError("Need a positive step count and equal, nonempty batches from each pool")
        self.steps = steps
        seeds = np.random.SeedSequence(seed).spawn(len(pools)+1)
        self.streams = [_cycle(p, per_source, s) for p, s in zip(pools, seeds)]
        self.rng = np.random.default_rng(seeds[-1])
        print(f"Window pools {[len(p) for p in pools]}, batch counts {[per_source]*len(pools)}, seed {seed}")

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batch = np.concatenate([next(stream) for stream in self.streams])
            if len(self.streams) > 1:
                self.rng.shuffle(batch)
            yield batch.tolist()


def train_loader(dataset, cfg, batch_size, num_workers, **kwargs):
    """For fixed budgets, num_epochs counts equal logging blocks, not dataset passes.

    Both cosine schedulers use len(loader) * num_epochs. Carry each source's own
    shuffled stream over block boundaries, so changing the logging interval does
    not discard windows from the larger pool.
    """
    if "max_train_steps" not in cfg:
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, **kwargs)
    if cfg.get("load_pretrained") or cfg.get("start_epochs", 0):
        raise ValueError("Fixed update runs start from scratch")
    blocks = cfg["num_epochs"]
    steps, remainder = divmod(cfg["max_train_steps"], blocks)
    if remainder:
        raise ValueError("max_train_steps must divide evenly into num_epochs logging blocks")
    kwargs.pop("drop_last", None)
    sampler = WindowBatchSampler(dataset, batch_size, steps, cfg.get("balance_sources", False),
                                 cfg.get("sampler_seed", 0))
    print(f"Training {blocks} blocks of {steps} updates, {steps*blocks} optimizer steps")
    return DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers, **kwargs)
