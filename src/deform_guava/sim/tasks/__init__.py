from .pour_mug import PourMug
from .rope_tasks import CoilRope, SeparateRopes, ThreadRing, WrapPost
from .rigid import CanInBin, CubeStackReverse, ShellGame
from .tshirt import FoldTShirt

TASKS = {t.name: t for t in (FoldTShirt, WrapPost, ThreadRing, SeparateRopes, CoilRope, PourMug, CubeStackReverse,
                                CanInBin, ShellGame)}
