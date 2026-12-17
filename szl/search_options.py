"""User choices for one solve() call (set at its start, like time_budget):
lemmas    - may the proof use known inequalities (Schur) as hypotheses;
symmetric - look for G-invariant certificates (cyclic / symmetric sums) and
            keep them unmerged; off = the plain machine-found certificate."""
lemmas = False
symmetric = False


def set_options(use_lemmas=False, use_symmetric=False):
    global lemmas, symmetric
    lemmas, symmetric = use_lemmas, use_symmetric
