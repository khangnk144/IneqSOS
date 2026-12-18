import sys

# Exact rational arithmetic can produce integers with thousands of digits
# (e.g. while rounding an SDP solution); Python >= 3.11 refuses to convert
# such ints to/from str by default, which would crash a search that is merely
# producing an ugly number.  The inputs here are the user's own formulas, so
# the denial-of-service guard behind that limit does not apply.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)
