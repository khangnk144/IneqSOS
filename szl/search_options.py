"""User choices for one solve() call (set at its start, like time_budget):
lemmas    - may the proof use known inequalities (Schur) as hypotheses;
symmetric - look for G-invariant certificates (cyclic / symmetric sums) and
            keep them unmerged; off = the plain machine-found certificate.
split     - when every other route failed: prove the cases C >= 0, C <= 0
            separately (and fuse them into one M*F = S, or one ordinary
            certificate with denominator M, when possible);
artin     - when every other route failed: look for M*F = S with M, S
            sums of squares (a general SOS denominator);
shorter   - after a proof is found: look for a multiplier giving fewer terms.
extra_degree - raise the degree cap of searches that have equality
            multipliers by this much (0 = cap at max(deg P, deg h)); set
            only temporarily by the degree ladder, never by the user."""
lemmas = False
symmetric = False
split = False
artin = False
shorter = False
extra_degree = 0


def set_options(use_lemmas=False, use_symmetric=False, use_split=False,
                use_artin=False, use_shorter=False):
    global lemmas, symmetric, split, artin, shorter
    lemmas, symmetric = use_lemmas, use_symmetric
    split, artin, shorter = use_split, use_artin, use_shorter
