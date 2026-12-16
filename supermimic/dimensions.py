"""State and simulation-context dimensions for SuperMimic."""

NUM_ACT_J = 29
BASE_STATE_DIM = 13 + 2 * NUM_ACT_J  # 71
BASE_XI_DIM = 33
HEAD_SHELL_DR_DIM = 10

# Legacy defaults kept for backward compatibility with g1 / h180 callers and tests.
STATE_DIM = BASE_STATE_DIM
XI_DIM = BASE_XI_DIM


def state_dim_for(num_passive: int = 0) -> int:
    return 13 + 2 * (NUM_ACT_J + int(num_passive))


def inv_dim_for(num_passive: int = 0) -> int:
    return 13 + 2 * (NUM_ACT_J + int(num_passive))


def xi_dim_for(head_shell_dr: bool = False) -> int:
    return BASE_XI_DIM + (HEAD_SHELL_DR_DIM if head_shell_dr else 0)
