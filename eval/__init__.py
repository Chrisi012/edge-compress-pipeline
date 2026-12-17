"""Evaluation, automated benchmarking, and Pareto sweep modules."""

__all__ = ["plot_pareto_frontier", "run_pareto_sweep"]


def __getattr__(name):
    # Avoid loading the sweep twice when invoked via python -m.
    if name in __all__:
        from eval import pareto_sweep

        return getattr(pareto_sweep, name)
    raise AttributeError(name)
