from .cloth import FoldCloth, FoldCloth3
from .pour import PourSoup, PourWater
from .pour_mug import PourMug
from .rope import PushRope, WhipRope
from .rope_tasks import CoilRope, SeparateRopes, ThreadRing, WrapPost
from .rigid import CanInBin, CubeStackReverse, ShellGame
from .tshirt import FoldTShirt

TASKS = {t.name: t for t in (PourWater, PourSoup, PushRope, WhipRope, FoldCloth, FoldCloth3, FoldTShirt,
                                WrapPost, ThreadRing, SeparateRopes, CoilRope, PourMug, CubeStackReverse, CanInBin,
                                ShellGame)}
