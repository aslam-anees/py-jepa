"""Additional extension points. Environments are supplied by the caller."""

from .losses import JEPALoss, SIGReg, VICRegLoss
from .masks import (
    MultiBlock3DMaskCollator,
    MultiBlockMaskCollator,
    RandomPatchMaskCollator,
    RandomTubeMaskCollator,
)
from .planning import CEMPlanner, MPPIPlanner, RandomShootingPlanner


def _registry(kind, **entries):
    def register(name, fn=None):
        def install(factory):
            entries[name] = factory
            return factory

        return install if fn is None else install(fn)

    def create(name, *args, **kwargs):
        if name not in entries:
            raise KeyError(f"Unknown {kind} {name!r}. Available: {sorted(entries)}")
        return entries[name](*args, **kwargs)

    return register, create


register_loss, create_loss = _registry("loss", jepa=JEPALoss, sigreg=SIGReg, vicreg=VICRegLoss)
register_mask, create_mask = _registry(
    "mask",
    multiblock=MultiBlockMaskCollator,
    multiblock3d=MultiBlock3DMaskCollator,
    tube=RandomTubeMaskCollator,
    random=RandomPatchMaskCollator,
)
register_planner, create_planner = _registry(
    "planner", cem=CEMPlanner, mppi=MPPIPlanner, random=RandomShootingPlanner
)
register_environment, create_environment = _registry("environment")
