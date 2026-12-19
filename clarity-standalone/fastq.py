"""Drop-in exact rationals for the whole proof chain.

Q behaves like fractions.Fraction for everything this code uses: Q(x),
Q(n, d), Q.from_float(f), isinstance(v, Q). Values are GMP rationals
(gmpy2.mpq): the same exact numbers, much faster on large ones.
CLARITY_FRACTIONS=python restores the standard library Fraction.
"""
import os
from fractions import Fraction

if os.environ.get('CLARITY_FRACTIONS') == 'python':
    Q = Fraction
else:
    import gmpy2
    _mpq = gmpy2.mpq
    _MPQ = type(_mpq(0))

    def _make(value=0, denominator=None):
        if denominator is not None:
            return _make(value)/_make(denominator)
        if isinstance(value, _MPQ):
            return value
        if isinstance(value, bool):
            return _mpq(int(value))
        if isinstance(value, str):
            f = Fraction(value)
            return _mpq(f.numerator, f.denominator)
        if isinstance(value, Fraction):
            return _mpq(value.numerator, value.denominator)
        if isinstance(value, float):
            if value != value or value in (float('inf'), float('-inf')):
                raise ValueError('cannot convert non-finite float to an exact rational')
            return _mpq(value)
        return _mpq(value)

    class _Rational(type):
        def __instancecheck__(cls, value):
            return isinstance(value, (_MPQ, Fraction))

        def __call__(cls, value=0, denominator=None):
            return _make(value, denominator)

    class Q(metaclass=_Rational):
        @staticmethod
        def from_float(value):
            return _make(float(value))

        @staticmethod
        def from_decimal(value):
            return _make(Fraction(value))
