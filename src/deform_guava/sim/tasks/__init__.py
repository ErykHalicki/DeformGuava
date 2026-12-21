from .pour_mug import PourMug
from .rope_tasks import SeparateRopes, ThreadRing, WrapPost
from .rigid import CanInBin, CubeStackReverse, ShellGame
from .tshirt import FoldTShirt

TASKS = {t.name: t for t in (FoldTShirt, WrapPost, ThreadRing, SeparateRopes, PourMug, CubeStackReverse,
                                CanInBin, ShellGame)}


def make_task(name: str, rig: str | None = None):
    """The task ``name`` on its own rig, or on ``rig`` (``rig.RIGS``) when given."""
    task = TASKS[name]()
    if rig is not None:
        task.rig = rig
    return task
