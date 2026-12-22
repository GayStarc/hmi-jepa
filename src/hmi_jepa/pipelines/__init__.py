"""Unified config-driven training, evaluation, and plotting pipelines."""


def run_experiment(*args, **kwargs):
    from .train_pipeline import run_experiment as run
    return run(*args, **kwargs)
