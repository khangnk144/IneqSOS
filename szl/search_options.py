"""User choices for one solve() call (set at its start, like time_budget):
lemmas    - may the proof use known inequalities (Schur) as hypotheses;
symmetric - look for G-invariant certificates (cyclic / symmetric sums) and
            keep them unmerged; off = the plain machine-found certificate.
extra_degree - raise the degree cap of searches that have equality
            multipliers by this much (0 = cap at max(deg P, deg h)); set
            only temporarily by the degree ladder, never by the user."""
lemmas = False
symmetric = False
extra_degree = 0


def set_options(use_lemmas=False, use_symmetric=False):
    global lemmas, symmetric
    lemmas, symmetric = use_lemmas, use_symmetric
