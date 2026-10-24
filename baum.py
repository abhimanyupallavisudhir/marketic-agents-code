from .abstraction import *



class BlocksWorld(MDP):
    def __init__(self, num_blocks: int, num_stacks: int = 4, num_colors: int = 4):
        # a state is a list of num_stacks vectors of the form:
        # [a0, a1, ... a_{num_blocks - 1}] where:
        # ai in range(num_colors) (where 0 indicates no block)
        # if ai = 0, then for all j > i, aj = 0

        # an action is a tuple (i, a) where:
        # i in range(1, num_stacks) is the stack to touch (so the 0th stack can never be touched)
        # a is "grab" or "drop"
        self.State = list[list[int]]
        self.Action = tuple[int, str]

        