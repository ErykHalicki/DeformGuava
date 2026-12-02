from .cloth import FoldCloth, FoldCloth3, FoldTShirt
from .pour import PourSoup, PourWater
from .rope import PushRope, WhipRope

TASKS = {t.name: t for t in (PourWater, PourSoup, PushRope, WhipRope, FoldCloth, FoldCloth3, FoldTShirt)}
