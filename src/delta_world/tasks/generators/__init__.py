"""Task-family generators: (initial state, goal, verifier) triples."""

from delta_world.tasks.generators.base import Generator
from delta_world.tasks.generators.family_a_timetravel import FamilyA
from delta_world.tasks.generators.family_b_merge import FamilyB
from delta_world.tasks.generators.family_c_schema import FamilyC
from delta_world.tasks.generators.family_d_clustering import FamilyD
from delta_world.tasks.generators.family_e_dataquality import FamilyE

GENERATORS: dict[str, Generator] = {"A": FamilyA(), "B": FamilyB(), "C": FamilyC(), "D": FamilyD(), "E": FamilyE()}
