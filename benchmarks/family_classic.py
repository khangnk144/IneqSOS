"""Hand-written classical families: simplex slices, rational inequalities,
non-SOS nonnegative forms (need a multiplier) and genuinely false statements."""

POS3 = "a>=0, b>=0, c>=0"
_SCHUR3 = "a*(a-b)*(a-c)+b*(b-a)*(b-c)+c*(c-a)*(c-b)"
_SCHUR4 = "a^2*(a-b)*(a-c)+b^2*(b-a)*(b-c)+c^2*(c-a)*(c-b)"


def _e(family, name, vars_, cond, expr, expected="PROVED", **extra):
    return dict(family=family, name=name, vars=vars_, cond=cond, expr=expr,
                expected=expected, **extra)


def simplex():
    f = "simplex"
    return [
        _e(f, "schur3_s3", "a,b,c", POS3 + ", a+b+c=3", _SCHUR3 + " >= 0"),
        _e(f, "schur4_s3", "a,b,c", POS3 + ", a+b+c=3", _SCHUR4 + " >= 0"),
        _e(f, "amgm3_s3", "a,b,c", POS3 + ", a+b+c=3", "(a+b+c)^3 >= 27*a*b*c"),
        _e(f, "cubes_cyc_s3", "a,b,c", POS3 + ", a+b+c=3",
           "a^3+b^3+c^3 >= a^2*b+b^2*c+c^2*a"),
        _e(f, "vasc_s3", "a,b,c", "a+b+c=3",
           "(a^2+b^2+c^2)^2 >= 3*(a^3*b+b^3*c+c^3*a)"),
        _e(f, "sumsq_s1", "a,b,c", POS3 + ", a+b+c=1", "a^2+b^2+c^2 >= 1/3"),
        _e(f, "schur_q_s1", "a,b,c", POS3 + ", a+b+c=1",
           "1 - 4*(a*b+b*c+c*a) + 9*a*b*c >= 0"),
        _e(f, "ab2_cyc_s3", "a,b,c", POS3 + ", a+b+c=3",
           "a^2*b+b^2*c+c^2*a+a*b*c <= 4"),
        _e(f, "pairs4_s1", "a,b,c,d", "a>=0, b>=0, c>=0, d>=0, a+b+c+d=1",
           "a*b+a*c+a*d+b*c+b*d+c*d <= 3/8"),
        _e(f, "cubes_s2_2var", "a,b", "a>=0, b>=0, a+b=2", "a^3+b^3 >= 2"),
    ]


def rational():
    f, P = "rational", "a>0, b>0, c>0"
    return [
        _e(f, "nesbitt", "a,b,c", P, "a/(b+c)+b/(c+a)+c/(a+b) >= 3/2"),
        _e(f, "iran1996", "a,b,c", P,
           "(a*b+b*c+c*a)*(1/(a+b)^2+1/(b+c)^2+1/(c+a)^2) >= 9/4"),
        _e(f, "harmonic3", "a,b,c", P, "1/(a+b)+1/(b+c)+1/(c+a) >= 9/(2*(a+b+c))"),
        _e(f, "cyc_ratio", "a,b,c", P, "a/b+b/c+c/a >= 3"),
        _e(f, "titu_a2_over_bc", "a,b,c", P,
           "a^2/(b+c)+b^2/(c+a)+c^2/(a+b) >= (a+b+c)/2"),
        _e(f, "nesbitt_sq", "a,b,c", P, "(a/(b+c))^2+(b/(c+a))^2+(c/(a+b))^2 >= 3/4"),
        _e(f, "harmonic2", "a,b", "a>0, b>0", "1/a+1/b >= 4/(a+b)"),
        _e(f, "a2_over_b_cyc", "a,b,c", P, "a^2/b+b^2/c+c^2/a >= a+b+c"),
    ]


def needs_multiplier():
    f = "needs_multiplier"
    motz = "x^4*y^2+x^2*y^4+z^6-3*x^2*y^2*z^2"
    robinson = ("x^6+y^6+z^6-(x^4*y^2+x^2*y^4+y^4*z^2+y^2*z^4+z^4*x^2+z^2*x^4)"
                "+3*x^2*y^2*z^2")
    return [
        _e(f, "motzkin", "x,y,z", "", motz),
        _e(f, "motzkin_z1", "x,y", "", "x^4*y^2+x^2*y^4+1-3*x^2*y^2"),
        _e(f, "motzkin_y1", "x,z", "", "x^4+x^2+z^6-3*x^2*z^2"),
        _e(f, "motzkin_scaled", "x,y,z", "",
           "16*x^4*y^2+4*x^2*y^4+z^6-12*x^2*y^2*z^2"),
        _e(f, "choi_lam", "x,y,z", "", "x^4*y^2+y^4*z^2+z^4*x^2-3*x^2*y^2*z^2"),
        _e(f, "choi_lam_z1", "x,y", "", "x^4*y^2+y^4+x^2-3*x^2*y^2"),
        _e(f, "robinson", "x,y,z", "", robinson),
        _e(f, "robinson_z1", "x,y", "",
           "x^6+y^6+1-(x^4*y^2+x^2*y^4+y^4+y^2+x^2+x^4)+3*x^2*y^2"),
    ]


def classic_negatives():
    f, D = "negatives", "DISPROVED"
    return [
        _e(f, "x2y2_ge_3xy", "x,y", "", "x^2+y^2 >= 3*x*y", D, witness=dict(x="1", y="1")),
        _e(f, "square_ge_4q", "a,b,c", POS3, "(a+b+c)^2 >= 4*(a*b+b*c+c*a)", D,
           witness=dict(a="1", b="1", c="1")),
        _e(f, "cubes_ge_4abc", "a,b,c", POS3, "a^3+b^3+c^3 >= 4*a*b*c", D,
           witness=dict(a="1", b="1", c="1")),
        _e(f, "motzkin_minus", "x,y,z", "", "x^4*y^2+x^2*y^4+z^6-4*x^2*y^2*z^2", D,
           witness=dict(x="1", y="1", z="1")),
        _e(f, "nesbitt_ge_2", "a,b,c", "a>0, b>0, c>0",
           "a/(b+c)+b/(c+a)+c/(a+b) >= 2", D, witness=dict(a="1", b="1", c="1")),
        _e(f, "schur_on_reals", "a,b,c", "", _SCHUR3 + " >= 0", D,
           witness=dict(a="-1", b="0", c="0")),
        _e(f, "q_ge_3_s3", "a,b,c", POS3 + ", a+b+c=3", "a*b+b*c+c*a >= 3", D,
           witness=dict(a="3", b="0", c="0")),
    ]
