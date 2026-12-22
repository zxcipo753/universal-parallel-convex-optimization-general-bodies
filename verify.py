#!/usr/bin/env python3
"""Finite checks for Parallel Convex Minimization on Every Known Convex Body.

Python 3.8+, single-threaded, standard library only, no file or network input.
All tests remain active with -O. Exact tests use integers and Fraction. The
Gaussian chart and numerical quadrature diagnostics use floating point.

The first block is adapted from the Peng-Wu Euclidean companion
(https://doi.org/10.5281/zenodo.25509493).
Its fixed-time quadrature and toy trajectories are comparison tests for the
earlier algorithm. The random-time law and correlated trace update are tested
separately below. No full-size execution or statistical guarantee is inferred.
"""
from fractions import Fraction as F
from random import Random
from math import isqrt, log, log1p, exp, sqrt
import itertools, math, random, functools, collections
from collections import Counter

import sys
verbose = "--details" in sys.argv
counts = Counter()


def require(cond, tag, info=None):
    if not cond:
        raise ArithmeticError((tag, info))
    counts[tag] += 1


def tr(M):
    return sum(r[i] for i, r in enumerate(M))


def diag(ds):
    return [[q if i == j else F(0) for j, q in enumerate(ds)] for i in range(len(ds))]


def eye(n):
    return diag([F(1)] * n)


def transpose(A):
    return list(map(list, zip(*A)))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def add(A, B, k=1):
    return [[x + k * y for x, y in zip(a, b)] for a, b in zip(A, B)]


def sub(A, B):
    return add(A, B, -1)


def scale(A, q):
    return [[q * x for x in r] for r in A]


def mul(A, B):
    return [[dot(r, c) for c in transpose(B)] for r in A]


def mv(A, x):
    return [dot(a, x) for a in A]


def outer(x):
    return [[a * b for b in x] for a in x]


def inv(A):
    n = len(A)
    M = [r + w for r, w in zip(A, eye(n))]
    for j in range(n):
        p = M[j][j]
        M[j] = [F(x, p) for x in M[j]]
        for i in range(n):
            if i == j:
                continue
            M[i] = [x - M[i][j] * y for x, y in zip(M[i], M[j])]
    return [r[n:] for r in M]


def psd(A):
    while A:
        if A != transpose(A) or A[0][0] < 0:
            return False
        if not A[0][0]:
            if any(A[0]):
                return False
            A = [r[1:] for r in A[1:]]
        else:
            A = add([r[1:] for r in A[1:]], outer(A[0][1:]), -F(1, A[0][0]))
    return True


def vec(rng, n):
    return [
        F(rng.randint(-3, 3)) * rng.choice([F(1, 16), F(1), F(5)]) for _ in range(n)
    ]


def gram(rng, n, a):
    A = scale(eye(n), F(a))
    for _ in range(rng.randrange(n + 1)):
        A = add(A, outer(vec(rng, n)))
    return A


def metric_tests(rng, m):
    for j in range(m):
        n = 2 + j % 3
        G = gram(rng, n, F(1, 8))
        G1 = gram(rng, n, F(1, 8))
        D = gram(rng, n, 1)
        R = inv(D)
        u, u0 = vec(rng, n), vec(rng, n)
        D1 = add(add(D, outer(u), 2), outer(u0), 2)
        R1 = inv(D1)
        U = inv(G)
        V = inv(add(G, R))
        V1 = inv(add(G1, R1))
        K = inv(add(D, U))
        Kalt = mul(G, mul(V, R))
        require(
            K == Kalt and psd(sub(R, K)) and psd(sub(scale(K, 9), R)), "parallel sum"
        )
        z = mv(V, mv(R, u))
        a = dot(u, mv(K, u))
        require(mv(G, z) == mv(K, u), "exact payment")
        L = mul(V, mul(sub(R, R1), V))
        require(psd(add(L, outer(z), -1 / (9 * (1 + a)))), "rank charge")
        dV = sub(V1, V)
        residue = add(dV, mul(V, mul(sub(G1, G), V)))
        require(sub(residue, L) == mul(dV, mul(add(G1, R1), dV)), "inverse residual")
        require(
            psd(add(sub(residue, L), mul(dV, dV), -F(1, 8))), "noncommutative square"
        )
        b = F(1, 1024)
        c = b / 32
        # Check BOTH endpoints of a segment enclosing the analytic W.
        # X -> X+2X^2 is matrix convex and need not be operator monotone.
        T = scale(outer(z), 1 / (1 + a))
        rhs = scale(mul(V, mul(sub(G1, G), V)), b)
        for endpoint in (0, 1):
            X = add(scale(T, endpoint * c), dV, -b)
            cap = scale(eye(n), F(1, 16))
            require(psd(sub(cap, X)) and psd(add(cap, X)), "endpoint increment norm")
            slack = add(sub(rhs, X), mul(X, X), -2)
            require(psd(slack), "square segment endpoint %d" % endpoint)
        require(psd(add(eye(n), mul(V, mul(G, V)), -2 * b)), "failure mark sign")
        if j % 10 == 0:
            B = 1 + sqrt(1 + float(a))
            h = B - 2 - log(B / 2)
            mu = float(dot(u, mv(R, u)))
            require(min(h, log(B / 2)) + 1e-11 >= log1p(2 * mu) / 72, "endpoint cost")


def true_column_tests():
    """Direct rational test of (A.17)–(A.18) for nonzero columns in dimension two.

    Choose the displacement AFTER fixing the measured metric, so that
    sqrt(1 + u.Ku) is rational. No surrogate or rounding in this check.
    """
    rng = Random(320027)
    I = eye(2)
    zeta, xi = F(1, 1024), F(1, 32768)

    def det(A):
        return A[0][0] * A[1][1] - A[1][0] * A[0][1]

    def positive(A):
        return A[0][1] == A[1][0] and A[0][0] >= 0 and A[1][1] >= 0 and det(A) >= 0

    def vector():
        return [F(rng.randint(1, 9), 7), F(rng.choice((-1, 1)) * rng.randint(1, 9), 5)]

    for j in range(320):
        G, child = (add(scale(I, F(1, 8)), outer(vector())) for _ in range(2))
        D = add(I, outer(vector()))
        R = inv(D)
        perturb = F(j % 2, 1 << 80)
        h = vector()
        measured = add(G, outer(h), perturb)
        K = inv(add(D, inv(measured)))
        x, u0 = vector(), vector()
        q = dot(x, mv(K, x))
        t = F(rng.randint(1, 8), 8)
        while q * t * t >= 1:
            t /= 2
        u = [2 * t * a / (1 - q * t * t) for a in x]
        root = (1 + q * t * t) / (1 - q * t * t)
        require(root > 1 and root**2 == 1 + dot(u, mv(K, u)), "exact metric root")
        R1 = inv(add(add(D, outer(u), 2), outer(u0), 2))
        V = inv(add(G, R))
        V1 = inv(add(child, R1))
        E = sub(V1, V)
        v = [a / (1 + root) for a in mv(K, u)]
        z = [a / (1 + root) for a in mv(V, mv(R, u))]
        zhat = mv(inv(measured), v)
        require(
            zhat == [a / (1 + root) for a in mv(inv(add(measured, R)), mv(R, u))],
            "measured column identity",
        )
        err = [a - b for a, b in zip(z, zhat)]
        require(
            dot(err, err) <= (192 * perturb * dot(h, h)) ** 2, "true to measured error"
        )
        L = mul(V, mul(sub(R, R1), V))
        rhs = scale(mul(V, mul(sub(child, G), V)), zeta)
        W = outer(z)
        larger = scale(W, ((1 + root) / root) ** 2)
        values = []
        for rank in (W, larger):
            X = add(scale(rank, xi), E, -zeta)
            values.append(add(X, mul(X, X), 2))
            require(
                positive(sub(scale(L, 9), rank)) and positive(sub(rhs, values[-1])),
                "direct rank and square" if rank is W else "larger rank and square",
            )
        if det(sub(values[1], values[0])) < 0:
            counts["indefinite square differences"] += 1
        if perturb:
            counts["direct perturbed metrics"] += 1
    require(counts["indefinite square differences"] > 0, "monotonicity rejected")


def check_constants():
    for p in [16, 17, 18, 32, 60, 128, 10**2, 10**4]:
        lam = p**4
        for d0 in (1, 2, 100, 2**20, 10**30):
            d = d0 * d0
            H = d0 * p * p
            B = 2**14 * p * p
            C = 1024 * d0 * p * p
            T = 2**70 * lam * H
            kappa = F(H, 2**36 * lam**2)
            beta = 4096
            require(kappa * (1 + F(40 * C * d, H * H)) <= d, "root payment reserve")
            require(kappa * T / (4 * beta) >= 2**14 * d, "cut cap")
            require(
                2**22 * lam * H < T / 2 and F(1, 4) + F(81 * 2**16 * lam, B * B) < F(1, 2),
                "stopping margin",
            )
            require(log(d) + log(lam) * 10 < lam, "scale range")
            require((512 * lam / 4 - 8 / 1024) > 150 * lam * log(2), "large mark")
            require(2 ** (-9 * 16) <= 2 ** (-100), "product tail")

    # Include exact threshold ties for both independent error budgets.
    for measurement, bisection in itertools.product((-1, 0, 1), repeat=2):
        for result in (F(1, 4) - F(1, 2**80), F(1, 4), F(1, 4) + F(1, 2**80)):
            measured = result - F(bisection, 64)
            true = measured - F(measurement, 64)
            if result >= F(1, 4):
                require(
                    measured >= F(15, 64) and true >= F(7, 32), "inverse guard pass"
                )
            else:
                require(
                    F(1, 2) - true > F(7, 32) and (F(1, 2) - true) ** 2 > F(1, 32),
                    "inverse guard failure",
                )
    # Exercise the outer step budgets at much smaller scales than in the proof.
    for n in (2, 3, 16):
        for D, M, root_steps in ((2, 6, 120 * n**1200), (n**4, n**50, 10 * n**1254)):
            step = F(D, M * root_steps)
            error = F(1, n**2600)
            gap = (
                F(D * M, root_steps)
                + F(D, n**2000)
                + (2 * D * error + error**2) / (2 * step)
            )
            require(gap < F(1, n**1200), "outer solver budget")


def quadrature():
    """Earlier fixed-time comparison, including the first unmatched moment."""
    # Monomial moments from weighted walks on the Jacobi matrix, in the monic basis.
    for m in list(range(2, 30)) + [65, 128]:
        v = [1] + [0] * (m - 1)
        # Start another truncated walk at H_1, the coefficient of 1/L_0
        # in the tilted measure. Compare to closed Gaussian moments.
        tilted = [0, 1] + [0] * (m - 2)
        moment = [1, 0]
        for i in range(2, 2 * m + 2):
            moment.append((i - 1) * moment[-2])
        for i in range(2 * m + 1):
            if i < 2 * m:
                require(v[0] == moment[i], "ordinary moment walk")
            else:
                require(moment[i] - v[0] == math.factorial(m), "first missing moment")
            if i <= 2 * m - 2:
                require(
                    (v[0], tilted[0]) == (moment[i], moment[i + 1]),
                    "symbolic tilted walk",
                )
            elif i == 2 * m - 1:
                require(
                    moment[i + 1] - tilted[0] == math.factorial(m), "first tilt miss"
                )

            def nxt(a):
                return [
                    (a[j - 1] if j else 0)
                    + ((j + 1) * a[j + 1] if j + 1 < len(a) else 0)
                    for j in range(len(a))
                ]

            v, tilted = nxt(v), nxt(tilted)
    for p in [16, 17, 31, 32, 33, 128, 500, 2**10, 2**22, 2**40, 2**64, 2**128]:
        lam = p**4
        k = lam.bit_length() - 1
        nu = 1 + isqrt((lam - 1) // k)
        m = 4096 * nu**2
        require(
            m * k >= 4096 * lam and m <= 1024 * lam and 256 * nu == 4 * isqrt(m),
            "quadrature parameters",
        )
        require(9 * sqrt(2) * 4 * sqrt(exp(1)) < 4096 / 32, "Taylor factor")
        require(2 * m * (k // 2 + 5) >= 4096 * lam, "analytic remainder")


def boundary_tests(rng):
    # theta is dyadic with S^2 = theta, r = theta*S.
    for j, h in itertools.product([0, 1, 5, 22, 40, 70], [1, 3, 20, 70]):
        S = F(1, 2**j)
        th = S * S
        r = S * th
        delta = F(1, 2**h)
        err = th * delta / 1024
        for sign, nu, pct in itertools.product(
            [-1, 1], [0, F(1, 10**12), F(1, 2), 1, 5], [0, 1, 5, 520, 1025]
        ):
            # The true comparison here is with F(x_*), not the unsmoothed minimum.
            g = delta * (F(15, 32) + pct)
            if nu == 0:
                require(th * g - err * 3 >= th * delta / 8, "zero slope")
                continue
            # Lower bound on the cut pairing at the threshold, even if value estimates err.
            pairing = (th * g + nu * r - err - (th * delta / 8 + 2 * err * sign)) / (
                th * nu
            )
            require(2 * S * pairing - S * S >= th, "boundary cut")
        require(
            th * delta / 8 - 2 * err >= th * delta / 10 and 3 * 10 + 2 < 40,
            "stage budget",
        )
    for _ in range(400):
        q = F(rng.randrange(-1000, 1001), 1000)
        v = F(rng.randrange(-1000, 1001), 1000)
        g = F(rng.randrange(-1000, 1001), 1000)
        a = F(1, 2 ** rng.randrange(1, 25))
        vp = min(1, max(-1, v - a * g))
        require(
            2 * a * g * (v - q) <= (v - q) ** 2 - (vp - q) ** 2 + a * a * g * g,
            "projected step",
        )
    for d in [1, 2, 3, 1024, 10**6, 10**22, 10**60, 10**100]:
        l = (2 * d).bit_length() - 1
        window = F(isqrt(l), 2)
        # log(2) lies between 1/2 and 1. This dyadic window never
        # needs a comparison to an exact transcendental number.
        require(F(l+1, 32) <= window**2 <= F(l, 2), 'boundary log window')
        for j in [1, 4, 10, 21, 60]:
            delta = F(1, 2**j)
            sig = delta / (256 * (1 + isqrt(d - 1)))
            r = F(1)
            while r > sig * window:
                r /= 8
            require(
                (r / sig) ** 2 <= window**2 and 25*sig**2*d < (delta/32)**2,
                "window and bias",
            )
            require(
                r <= sig*window < 8*r,
                "dyadic radius",
            )


def quadrature_rule(m):
    # Independent Sturm bisection, orthogonal polynomial weights, small orders only.
    import math

    def count(x):
        sign = 1
        n = 0
        prev, cur = 1.0, x
        for i in range(1, m + 1):
            if cur:
                s = 1 if cur > 0 else -1
                if s != sign:
                    n += 1
                sign = s
            prev, cur = cur, x * cur - i * prev
        return m - n

    rule = []
    for i in range(m):
        a, b = -2 * sqrt(m), 2 * sqrt(m)
        for _ in range(90):
            x = (a + b) / 2
            if count(x) <= i:
                a = x
            else:
                b = x
        x = (a + b) / 2
        v = [1.0, x]
        for j in range(1, m - 1):
            v.append((x * v[-1] - sqrt(j) * v[-2]) / sqrt(j + 1))
        rule.append((x, 1 / math.fsum(y * y for y in v)))
    return rule


def quadrature_numeric():
    for m in (2, 3, 4, 9, 16, 28, 50):
        L = 4 * sqrt(m)
        rule = quadrature_rule(m)
        exact = [1.0]
        for j in range(1, 2 * m + 1):
            exact.append((j - 1) * exact[j - 2] if j % 2 == 0 else 0.0)
        for k in range(2 * m - 1):
            obs = math.fsum(p * (1 + z / L) * z**k for z, p in rule)
            target = exact[k] + exact[k + 1] / L
            require(abs(obs - target) < 1e-10 * max(1, target), "numeric Jacobi rule")
        for a in (0.01, 0.1, 0.3, 1.0):
            t = 1 / (4096 * sqrt(32))
            val = sum(p * (1 + z / L) * math.sin(a * z * t) for z, p in rule) * exp(
                -0.5 * a * a * (1 - t * t)
            )
            require(abs(val - a * t * exp(-0.5 * a * a) / L) < 1e-14, "heat direction")
            require(
                all(abs(z) <= 2 * sqrt(m) and 1 + z / L >= 0.5 for z, _ in rule),
                "tilt positivity",
            )

    # Inverting the heat kernel on the bounded-test obstruction before truncation.
    # Polynomials are little-endian coefficient vectors.
    def prod(x, y):
        z = [F(0)] * (len(x) + len(y) - 1)
        for j, v in enumerate(x):
            for i, u in enumerate(y):
                z[i + j] += v * u
        return z

    def heat(x, t, s2):
        out = [F(0)] * len(x)
        for j, c in enumerate(x):
            M = F(1)
            for k in range(0, j + 1, 2):
                if k:
                    M *= s2 * (k - 1)
                out[j - k] += c * math.comb(j, k) * M * t ** (j - k)
        return out

    for m in range(1, 13):
        h0, h1 = [1], [0, 1]
        for j in range(1, m):
            nxt = [0] + h1
            for i, v in enumerate(h0):
                nxt[i] -= j * v
            h0, h1 = h1, nxt
        for i, v in enumerate(h0):
            h1[i] -= isqrt(m) * v
        sq = prod(h1, h1)
        for t in [F(1, 4), F(1, 4096), F(1, 2**50)]:
            invheat = heat(sq, 1 / t, 1 - 1 / t**2)
            require(heat(invheat, t, 1 - t * t) == sq, "inverse heat polynomial")


def chart_tests(seed, paths):
    # Comparison with the earlier fixed-time rule on rescaled Gaussian charts.
    from math import exp, log, log1p, sqrt, fsum, hypot, erf, erfc, pi, sin, cos

    worst = collections.defaultdict(float)

    def check(condition, *why):
        if not condition:
            raise AssertionError(why)

    def close(name, err, limit):
        check(math.isfinite(err) and abs(err) <= limit, name, err, limit)
        worst[name] = max(worst[name], abs(err))

    def nodes(n, rho):
        c = type(rho)(2)
        out = []
        for i in range(1, n + 1):
            c = c * (n - i + 1) / (n + i)
            out.append((rho * i * i / (n * n), c, c / (4 * i * i), c if i % 2 else -c))
        return out

    def algebra():
        for n in list(range(1, 21)) + [26, 32, 40]:
            row = nodes(n, F(1, 64))
            for k in range(n):
                check(
                    sum(c * t**k for t, _, _, c in row) == int(k == 0), "endpoint", n, k
                )
                counts["rational_moments"] += 1
            check(sum(g for _, _, g, _ in row) <= 1, "tangent mass")
            for t, b, g, c in row:
                check(
                    0 < b == abs(c) <= 2 and g * t == b * F(1, 256 * n * n), "weights"
                )
        # Exact scalar slack and frozen derivative at rational switches.
        for r in [F(i, 2) for i in range(-4, 13)]:
            for t in [F(0), F(1, 4), F(2), max(0, r) ** 2]:
                for x in [F(i, 3) for i in range(-18, 19)] + (
                    [(r * r - t) / (2 * r)] if r > 0 else []
                ):
                    y = max(0, max(r, 0) ** 2 - t)
                    new = max(0, max(r - x, 0) ** 2 - t - x * x)
                    slopes = ([0] if not y else []) + (
                        [-2 * r] if r > 0 and r * r >= t else []
                    )
                    check(all(new >= y + g * x for g in slopes), "support", r, t, x)
                    if r > 0:
                        sw = (r * r - t) / (2 * r)
                        check((new > 0) == (x < sw), "switch")
                        check((max(0, r - x) ** 2 == t + x * x) == (x == sw), "tie")
                    else:
                        check(new == 0, "inactive replacement")
                    counts["rational_slacks"] += 1
        for j in range(-60, 601):
            l = 2.0**j
            z = sqrt(1 + l)
            # Stable evaluation of the radial function and its conjugate gap.
            delta = l / (1 + z)
            dual = log1p(delta / 2)
            check(
                min(delta - dual, dual) >= log1p(2 * l) / 8 - 1e-14, "radial bound", j
            )
            check((1 + z) ** 2 >= 1 + l - 1e-14 * (1 + l), "rank one")
        # A control where the previous square-root penalty cannot pay a fixed
        # multiple of the log for an arbitrarily large second endpoint.
        check(512 * (1 - 1 / sqrt(1 + 2.0**200)) < 18 * log1p(2.0**201), "control")

    def plus(x, y, a=1.0):
        return (x[0] + a * y[0], x[1] + a * y[1])

    def times(x, a):
        return x[0] * a, x[1] * a

    def dot(x, y):
        return x[0] * y[0] + x[1] * y[1]

    def dist(x, y):
        return hypot(x[0] - y[0], x[1] - y[1])

    def clip_poly(poly, u, b):
        """Intersect a closed polygon with u.z >= b."""
        out = []
        p = poly[-1]
        a = dot(u, p) - b
        for q in poly:
            t = dot(u, q) - b
            if (a < 0) != (t < 0):
                out.append(plus(p, plus(q, p, -1), a / (a - t)))
            if t >= 0:
                out.append(q)
            p, a = q, t
        return out

    def minimize(poly, fg):
        """Return the best sampled primal point/value, never a lower bound."""
        val = math.inf
        for _ in range(150):
            x = (
                fsum(p[0] for p in poly) / len(poly),
                fsum(p[1] for p in poly) / len(poly),
            )
            f, g = fg(x)
            if f < val:
                val, z = f, x
            if max(dot(g, plus(x, p, -1)) for p in poly) < 3.0e-11:
                break
            sub = clip_poly(poly, times(g, -1), -dot(x, g))
            if not sub:
                break
            poly = sub
        return z, val

    def phi(a, s, t):
        return max(0.0, max(0.0, 4 * a - s) ** 2 - t) / (16 * a * a)

    BETA = 4096.0
    TAU = 0.0001

    def log_upper(x):
        """Rational upper bound for log(x), x >= 1."""

        def series(s):
            t = (s - 1) / (s + 1)
            terms = 12
            total = sum(t ** (2 * i + 1) / (2 * i + 1) for i in range(terms))
            tail = t ** (2 * terms + 1) / ((2 * terms + 1) * (1 - t * t))
            return 2 * (total + tail)

        check(x >= 1, "log range")
        k = x.numerator.bit_length() - x.denominator.bit_length()
        if x < 2**k:
            k -= 1
        return k * series(F(2)) + series(x / 2**k)

    def rational_payment(pred, sample):
        """Certify the rounded model at a cut, independently of the primal solve.

        Treat every stored binary float as an exact rational. The recorded box
        clipped by the stored halfspaces is maintained by exact intersections.
        A point below the payment must satisfy every tangent cut below.
        """
        rows = [(tuple(map(F, e)), F(b), F(a), F(t)) for e, b, a, t, _ in pred.rows]
        e, b, _, _ = rows[-1]
        pred.exact_poly = clip_poly(pred.exact_poly, e, b + 1)
        poly = pred.exact_poly
        check(poly, "empty rational polygon")
        paid = (
            F(9, 16) * len(rows)
            + F(BETA) / 2 * sum(F(row[4][1]) ** 2 for row in pred.rows)
            + 18 * log_upper(F(pred.D))
        )
        z = tuple(map(F, sample))
        for _ in range(80):
            x, y = z
            value = (
                (F(BETA) * y * y + F(TAU) * x * x) / 2 + F(pred.lin) * x + F(pred.off)
            )
            g = (F(TAU) * x + F(pred.lin), F(BETA) * y)
            for e, b, a, t in rows:
                r = max(0, 4 * a - dot(e, z) + b)
                if r * r > t:
                    value += (r * r - t) / (16 * a * a)
                    g = plus(g, e, -r / (8 * a * a))
            counts["rational payment planes"] += 1
            # Keep value + g.(p-z) <= paid. An empty polygon excludes
            # every such p without using feasibility of the sample.
            poly = clip_poly(poly, times(g, -1), value - dot(g, z) - paid)
            if not poly:
                counts["rounded model payments certified"] += 1
                return
            # Any rational evaluation point is valid. Rounding limits bit growth.
            z = tuple(F(float(sum(p[i] for p in poly) / len(poly))) for i in (0, 1))
        raise ArithmeticError(("payment not certified", len(rows)))

    class Predict:
        def __init__(self, box):
            self.poly = box
            self.exact_poly = [tuple(map(F, z)) for z in box]
            self.rows = []
            self.D = 1.0
            self.lin = self.off = self.v2 = self.paid = 0.0
            self.y2 = self.reward = 0.0

        def fg(self, z, price=None, base=None, new=None):
            x, y = z
            val = 0.5 * (BETA * y * y + TAU * x * x) + self.lin * x + self.off
            g = (TAU * x + self.lin, BETA * y)
            for e, b, a, t, _ in self.rows:
                s = dot(e, z) - b
                if base is not None:
                    r = 4 * a - dot(e, base) + b
                    if r <= 0:
                        continue
                    t = (0.5 * (r + t / r)) ** 2
                part = phi(a, s, t)
                val += part
                if part:
                    g = plus(g, e, -(4 * a - s) / (8 * a * a))
            if price is not None:
                u = x - price
                l = u * u / self.DK
                den = 1 + sqrt(1 + l)
                val += BETA * (l / den - log1p(0.5 * l / den))
                g = plus(g, (BETA * u / (self.DK * den), 0.0))
            if new:
                e, b = new
                s = dot(e, z) - b
                val -= 0.375 * log(s)
                g = plus(g, e, -0.375 / s)
            return val, g

        def predict(self, price, G):
            self.DK = self.D + 1 / G
            self.price = price
            self.m, _ = minimize(self.poly, lambda z: self.fg(z, price))
            return self.m

        def cut(self, e, star):
            m, c = self.m, self.price
            b = dot(e, m)
            check(
                dot(e, star) - b >= 2 - 1.0e-7 and hypot(*e) <= 1 + 1.0e-9,
                "target cut",
                m,
                e,
                star,
            )
            self.poly = clip_poly(self.poly, e, b + 1.0)
            check(self.poly, "empty polygon")
            z, _ = minimize(self.poly, lambda x: self.fg(x, c, m, (e, b)))
            p = plus(z, m, -1)
            a = dot(e, p)
            check(a >= 1 - 1.0e-7, "infeasible update")
            u, u0 = z[0] - c, m[0] - c
            v = u / (self.DK * (1 + sqrt(1 + u * u / self.DK)))
            old = self.D
            self.D += 2 * (u * u + u0 * u0)
            self.v2 += v * v
            self.lin += BETA * v
            self.off -= BETA * v * c
            self.y2 += p[1] * p[1]
            self.reward += v * (star[0] - c)
            for row in self.rows:
                row[3] += dot(row[0], p) ** 2
                counts["old_cut_updates"] += 1
            self.rows.append([e, b, a, 0.0, p])
            self.paid += 0.5625 + BETA * 0.5 * p[1] ** 2 + 18 * log(self.D / old)
            sample, primal = minimize(self.poly, self.fg)
            close("transfer", self.fg(z)[0] - primal, 3.0e-5)
            check(primal >= self.paid - 5.0e-5, "primal diagnostic", primal, self.paid)
            rational_payment(self, sample)
            check(self.v2 + 1 / self.D <= 9 + 1.0e-10, "scalar diagnostic")
            xx, xy, yy = 1.0, 0.0, 1.0
            total = 0.0
            for e1, b1, a1, t1, p1 in reversed(self.rows):
                x, y = e1
                close(
                    "future_squares",
                    (x * x * (xx - 1) + 2 * x * y * xy + y * y * (yy - 1) - t1)
                    / (1 + t1),
                    1e-8,
                )
                total += phi(a1, dot(e1, star) - b1, t1)
                xx += p1[0] ** 2
                xy += p1[0] * p1[1]
                yy += p1[1] ** 2
            ld = log(xx * yy - xy * xy)
            check(
                total <= 18 * ld + 1.0e-7 and ld <= log(self.D) + self.y2 + 1.0e-7,
                "reverse count",
            )
            check(
                0.5 * len(self.rows)
                <= 0.5 * TAU * star[0] ** 2
                + BETA * (0.5 * star[1] ** 2 + self.reward)
                + 1.0e-6,
                "prefix",
            )
            counts["cuts"] += 1
            return v

    def normal_pdf(z):
        return exp(-z * z / 2) / sqrt(2 * pi)

    @functools.lru_cache(None)
    def rule(m):
        # m points per Gaussian standard deviation. Extend to nine deviations.
        return [(j / m, normal_pdf(j / m) / m) for j in range(-9 * m, 9 * m + 1)]

    class Oracle:
        """f(u)=offset+l*u+k*abs(u). The physical extension is piecewise affine."""

        def __init__(self, l, k, grad):
            self.l, self.k, self.grad = l, k, grad
            self.offset = 37.0
            self.calls = 0

        def batch(self, points):
            endpoints = [p / max(1.0, abs(p)) for p in points]
            self.calls += len(points)
            if self.grad:
                flip = -1 if sum(endpoints) < 0 else 1
                ans = []
                for u in endpoints:
                    check(abs(0.5 * u) < 1, "open ray")
                    # One cell is exact on each such ray, ties may see the batch.
                    slope = self.l + self.k * (1 if u > 0 else -1 if u < 0 else flip)
                    ans.append(slope * u)
            else:
                self.calls += 1
                ans = [
                    (self.offset + self.l * u + self.k * abs(u)) - self.offset
                    for u in endpoints
                ]
            return [(2 + v) * max(1.0, abs(p)) for p, v in zip(points, ans)]

    class Chart:
        def __init__(self, oracle, x, R, A, sigma, mu, correction=0.0):
            self.o, self.x, self.R, self.A = oracle, x, R, A
            self.sigma, self.mu, self.corr = sigma, mu, correction
            # Exact cell integration for the toy oracle by linear interpolation.
            # The analytic cross-check below uses l,k instead of these replies.
            v = oracle.batch([-2.0, -1.0, 0.0, 1.0, 2.0])
            self.base = v[0]
            self.slope = v[1] - v[0]
            self.jumps = [(i - 1.0, v[i + 2] - 2 * v[i + 1] + v[i]) for i in range(3)]
            self.lines = [
                (v[i] - (i - 2) * (v[i + 1] - v[i]), v[i + 1] - v[i]) for i in range(4)
            ]

        def score(self, y, extra=0.0):
            """Integrate (A.22) on four affine cells, independently of obs().
            Given the standardized sum of the two Gaussian noises, the
            conditional second score is (z^2-1)/s^2. Its first two integrals
            at a cell endpoint use -z phi(z) and -(1+z^2) phi(z)."""
            p = self.x + self.R * y
            s = hypot(self.sigma, self.R * extra)
            lo = lo1 = total = 0.0
            for i, (a, b) in enumerate(self.lines):
                if i < 3:
                    z = (i - 1.0 - p) / s
                    phi = normal_pdf(z)
                    hi, hi1 = -z * phi, -(1 + z * z) * phi
                else:
                    hi = hi1 = 0.0
                total += (a + b * p) * (hi - lo) + b * s * (hi1 - lo1)
                lo, lo1 = hi, hi1
            return self.A * self.R**2 * (total / (s * s) + self.mu)

        def obs(self, y, extra=0.0):
            """Conditional value, slope and Hessian from an oracle stencil.
            The positive-part integral and its two Gaussian scores are exact."""
            x = self.x + self.R * y
            s = hypot(self.sigma, self.R * extra)
            f, g, h = self.base + self.slope * (x + 2), self.slope, 0.0
            for t, b in self.jumps:
                z = (x - t) / s
                w, p = 0.5 * erfc(-z / sqrt(2)), normal_pdf(z)
                f += b * ((x - t) * w + s * p)
                g += b * w
                h += b * p / s
            return (
                self.A * (f + 0.5 * self.mu * (x * x + (self.R * extra) ** 2)),
                self.A * self.R * (g + self.mu * x),
                self.A * self.R**2 * (h + self.mu),
            )

        def exact(self, z):
            a, p = z
            x, l, k = self.x + self.R * a, self.o.l, self.o.k
            s = hypot(self.sigma, p * self.R)
            f, g, h = l * x, l, 0.0
            # 2 max(1,|x|) = |x+1|+|x-1|.
            for v, w in [(x + 1, 1.0), (x - 1, 1.0), (x, k)]:
                t = erf(v / (sqrt(2) * s))
                u = sqrt(2 / pi) * exp(-0.5 * (v / s) ** 2)
                f += w * (v * t + s * u)
                g += w * t
                h += w * u / s
            return (
                self.A * (f + 0.5 * self.mu * (x * x + (self.R * p) ** 2)) - log(p),
                (
                    self.A * self.R * (g + self.mu * x),
                    self.A * self.R**2 * (h + self.mu) * p - 1 / p,
                ),
            )

        def target(self):
            # Independent bisections for the known optimum and correct bin only.
            pl, pu = FLOOR, CEIL
            for _ in range(50):
                p = (pl + pu) / 2
                al, au = -LIMIT, LIMIT
                for _ in range(50):
                    a = 0.5 * (al + au)
                    if self.exact((a, p))[1][0] > 0:
                        au = a
                    else:
                        al = a
                if self.exact((a, p))[1][1] > 0:
                    pu = p
                else:
                    pl = p
            return a, p

        def local_pool(self, y, m):
            a, p = y
            pool = [
                (a + p * w, wt * self.obs(a + p * w)[0], 0.5 * w * w)
                for w, wt in rule(m)
            ]

            def fg(z):
                a1, p1 = z
                t, g, h = 0.0, 0.0, 0.0
                for v, w, c in pool:
                    u = (v - a1) / p1
                    obs = w * exp(min(40.0, c - u * u * 0.5)) * p / p1
                    t += obs
                    g += u * obs
                    h += (u * u - 1) * obs
                return t - log(p1), (g / p1, (h - 1) / p1)

            return fg

    LIMIT, FLOOR, CEIL = 8.0, 0.0625, 4.0
    HX, H, RAD = 0.069, 0.049, 0.040
    THETA = RAD / (4 * H)
    TOL = 1.0e-5

    def local(chart, y, cur, b):
        """Refine any suspect local constraint or gap against closed formulas."""
        for m in (1, 2, 4, 8, 16, 32, 64):
            fg = chart.local_pool(y, m)
            ref = chart.local_pool(cur, m)(cur)[0]

            def project(x):
                v = ((x[0] - y[0]) * H / HX, x[1] - y[1])
                v = times(v, min(1.0, RAD / max(hypot(*v), 1.0e-25)))
                return max(-LIMIT, min(LIMIT, y[0] + v[0] * HX / H)), max(
                    FLOOR, min(CEIL, y[1] + v[1])
                )

            z = y
            for _ in range(90):
                f, g = fg(z)
                # Steepest step in local coordinates. The test boxes are inactive.
                q = project(plus(z, ((HX / H) ** 2 * g[0], g[1]), -0.11 * z[1] ** 2))
                if dist(q, z) < 1.0e-10:
                    break
                z = q
            f, g = fg(z)
            val, gg = chart.exact(z)
            err = max(abs(f - val), dist(g, gg), abs(ref - chart.exact(cur)[0]))
            vi = dot(g, plus(z, y, -1)) + RAD * hypot(g[0] * HX / H, g[1])
            fail = f > (1 - THETA) * ref + THETA * b + TOL
            if err > 1.0e-8 or vi > TOL / 100:
                counts["local_refinements"] += 1
                if fail and val <= (1 - THETA) * chart.exact(cur)[0] + THETA * b + TOL:
                    counts["spurious_cuts"] += 1
                continue
            close("local_score", err, 1e-8)
            check(
                hypot((z[0] - y[0]) * H / HX, z[1] - y[1]) <= RAD + 1.0e-9, "locality"
            )
            if not fail:
                return z, None
            direction = (-THETA * HX * g[0], -THETA * H * g[1])
            rhs = dot(g, plus(y, z, -1)) + TOL / 3
            check(
                rhs > 3 * hypot(*direction), "invalid empirical plane", rhs, direction
            )
            # In these tests the plane itself gives the separating normal.
            return cur, times(direction, 1 / hypot(*direction))
        raise AssertionError(("local unresolved", y, cur, err, vi))

    def residual(chart, v, nd, score=False):
        if not score:
            return chart.obs(0.0, 1.0)[2] - fsum(
                c * chart.obs(t * v, sqrt(1 - t * t))[2] for t, _, _, c in nd
            )
        # Integrate the uniform random index and the inner Gaussian noises.
        return (
            chart.score(0.0, 1.0)
            + chart.corr
            - fsum(
                c * (chart.score(t * v, sqrt(1 - t * t)) + chart.corr)
                for t, _, _, c in nd
            )
        )

    def aux(chart, M, S, nd, m, q=0.0, direct=False, score=False):
        """Integrate both independent copies conditional on each shared v.
        direct=True evaluates the tangent at q for a separate drift test."""
        G = dG = tangent = b0 = energy = de = 0.0
        for t, b, g, _ in nd:
            s = sqrt(1 - t * t * S)
            for z, r in rule(m):
                y = t * M + s * z
                if score and not direct:
                    h = chart.score(y)
                else:
                    f, gf, h = chart.obs(y)
                h += chart.corr
                G += b * r * h
                dG += b * t * r * h * z / s
                b0 += g * t * r * y * h
                if direct:
                    gf += y * chart.corr
                    tangent += (
                        g
                        * r
                        * (
                            chart.obs(q)[0]
                            + 0.5 * chart.corr * (q * q - y * y)
                            - f
                            + gf * (y - q)
                        )
                    )
        s = sqrt(1 - S)
        for z, r in rule(m):
            v = M + s * z
            # Independence given v lets us take this product of conditional
            # integrals. raw_pair() separately samples the signed probes.
            obs = residual(chart, v, nd, score) * residual(chart, v, nd, score)
            energy += r * obs
            de += r * z * obs / s
        return G, dG, b0, energy, de, tangent

    def refined_aux(chart, M, S, nd, eta):
        ref = aux(chart, M, S, nd, 24)
        prev = None
        for m in (1, 2, 4, 8, 16, 24):
            a = aux(chart, M, S, nd, m, score=True)
            err = max(abs(i - j) for i, j in zip(ref, a)) / eta
            if prev is not None and err < 2.0e-8:
                close("price_inputs", err, 2.0e-8)
                return a
            prev = a
            counts["price_refinements"] += 1
        raise AssertionError("price refinement")

    class Mark:
        def __init__(self):
            self.G = None
            self.total = None
            self.b = 1 / 1024

        def move(self, G, D, S):
            V = 1 / (G + 1 / D)
            new = exp(self.b * (25 * S / 32 - V))
            if self.G is not None:
                before = self.total + self.Q * (G - self.G)
                check(before > 0 and new <= before + 2e-11, "new scalar mark")
                counts["scalar_resets"] += 1
            self.G = G
            self.total = new
            self.Q = self.b * V * V * new

    scalar_rule = quadrature_rule(4)

    def tilted(rng, L):
        return rng.choices(
            [z for z, _ in scalar_rule], [p * (1 + z / L) for z, p in scalar_rule]
        )[0]

    def solve(chart, rng):
        nd = nodes(3, 0.5)
        eta = nd[0][0] / 4
        q, pstar = chart.target()
        star = (q / HX, pstar / H)
        optimum = chart.exact((q, pstar))[0]
        b = math.ceil(optimum * 1.0e7) / 1.0e7
        cur = (0.0, 1.0)
        box = [
            (x / HX, y / H)
            for x, y in [(-LIMIT, FLOOR), (LIMIT, FLOOR), (LIMIT, CEIL), (-LIMIT, CEIL)]
        ]
        pred = Predict(box)
        M = S = 0.0
        marks = Mark()
        accepted = 0
        for _ in range(160):
            G, dG, b0, E, bE, _ = refined_aux(chart, M, S, nd, eta)
            check(G > 0.25 and E >= 0, "auxiliary guard")
            marks.move(G, pred.D, S)
            price = (b0 + 10 * bE + 0.05 * dG * marks.Q) / (eta * HX * G)
            m = pred.predict(price, G)
            while True:
                y = plus(times(cur, 1 - THETA), (HX * m[0], H * m[1]), THETA)
                z, e = local(chart, y, cur, b)
                if e is not None:
                    break
                check(
                    chart.exact(z)[0]
                    <= (1 - THETA) * chart.exact(cur)[0] + THETA * b + 1.01 * TOL,
                    "acceptance",
                )
                cur = z
                accepted += 1
                counts["acceptances"] += 1
                if (
                    accepted >= 38
                    or chart.obs(cur[0], cur[1])[0] - log(cur[1]) - b < 2.0e-6
                ):
                    gap = chart.exact(cur)[0] - optimum
                    close("box_gap", gap, 0.002)
                    return cur
            v = pred.cut(e, star)
            w = v / (5 * G)
            S += w * w
            check(S <= 0.5, "covariance", S)
            M += w * tilted(rng, 8)
            counts["biased_steps"] += 1
        raise AssertionError("toy horizon")

    def integrated(grad, seed):
        rng = random.Random(seed)
        sign = rng.choice([-1, 1])
        o = Oracle(sign * rng.uniform(0.58, 0.78), rng.uniform(0.055, 0.18), grad)
        A, mu, sig = 0.5, 0.28, 0.33
        x, R = 0.0, 1 / sqrt(mu * A)
        before = counts["cuts"]
        for j in range(4):
            A *= 2
            ch = Chart(o, x, R, A, sig, mu)
            a, p = solve(ch, rng)
            x, R = x + R * a, R * p
            check(R > 0 and abs(x) < 5, "frame")
            counts["chart_updates"] += 1
        out = x / max(1.0, abs(x))
        gap = o.l * out + o.k * abs(out) + abs(o.l) - o.k
        check(abs(out) <= 1 and 0 <= gap + 1.0e-12 and gap < 0.55, "projected gap", gap)
        counts["mixed_runs"] += int(counts["cuts"] - before >= 2)
        worst["toy_output_gap"] = max(worst["toy_output_gap"], gap)
        counts["stencil_calls"] += o.calls
        counts["gradient_runs" if grad else "value_runs"] += 1

    def drift(rng):
        ch = Chart(
            Oracle(0.47, 0.27, False),
            rng.uniform(-0.5, 0.6),
            0.79,
            1.2,
            0.6,
            0.24,
            0.11,
        )
        M, S = rng.uniform(-1.3, 1.3), rng.uniform(0.02, 0.21)
        nd = nodes(2, 0.7)
        eta = nd[0][0] / 4
        q = rng.uniform(-1, 1)
        G, dG, b0, E, bE, T = aux(ch, M, S, nd, 8, q, True)
        check(T >= 0, "tangent")
        # Explicitly test the common outer score and an incorrect replacement.
        vals = [(z, wt, residual(ch, M + sqrt(1 - S) * z, nd)) for z, wt in rule(8)]
        wrong = (
            2
            * sum(p * r for z, p, r in vals)
            * sum(z * p * r for z, p, r in vals)
            / sqrt(1 - S)
        )
        check(E >= -1.0e-12, "negative energy")
        if abs(wrong - bE) > 1.0e-5:
            counts["independent_outer_detected"] += 1
        Q = rng.uniform(0.3, 1.5)
        ew, gw = 4.2, 0.7
        c = (b0 + ew * bE + gw * Q * dG) / (eta * HX * G)
        v = rng.choice([-1, 1]) * rng.uniform(0.3, 0.7)
        B, L = 2.0, 9.0
        w = v / (B * G)
        check(S + w * w <= 0.5, "scalar size")
        expected = -(eta * HX / (B * L)) * v * (q / HX - c)
        kept = False
        for m in (1, 2, 3, 4, 6, 8):
            total = 0.0
            opposite = 0.0
            for z, wt in rule(m):
                G1, _, _, E1, _, T1 = aux(ch, M + w * z, S + w * w, nd, m, q, True)
                total += (
                    wt
                    * (1 + min(1, max(-1, z / L)))
                    * ((T1 - T) + ew * (E1 - E) + gw * Q * (G1 - G))
                )
                opposite += (
                    wt
                    * (1 - min(1, max(-1, z / L)))
                    * ((T1 - T) + ew * (E1 - E) + gw * Q * (G1 - G))
                )
            if abs(total - expected) < 3.0e-10:
                close("drift", total - expected, 3.0e-10)
                counts["drift_identities"] += 1
                if abs(expected) > 1.0e-5:
                    check(abs(opposite - expected) > 1.0e-5, "reversed bias undetected")
                    counts["reversed_bias_detected"] += 1
                kept = True
                break
            counts["drift_refinements"] += 1
        check(kept, "drift unresolved", total, expected)

    def raw_pair(rng, n=5000):
        # Genuine unintegrated two-probe rows, both query points fixed first.
        # Random stencils cover both oracle interfaces. This is a moment
        # diagnostic. It has sampling noise even for correct code.
        o = Oracle(0.25, 0.66, rng.randrange(2))
        ch = Chart(o, 0.23, 0.95, 1.0, 0.81, 0.45, 0.13)
        M, S = 0.94, 0.18
        nd = nodes(1, 0.77)
        true = aux(ch, M, S, nd, 16)
        sq = sqrt(1 - S)
        sums, sqs = [0.0] * 3, [0.0] * 3
        for _ in range(n):
            z = rng.gauss(0.0, 1.0)
            v = M + sq * z
            args = []
            for j in range(2):
                b = 0.77 if rng.getrandbits(1) else 0.0
                y = b * v + sqrt(1 - b * b) * rng.gauss(0.0, 1.0)
                p = ch.x + ch.R * y
                noise = rng.gauss(0.0, 1.0)
                args.append((p + ch.sigma * noise, (noise**2 - 1), -2 if b else 2))
            replies = o.batch([a[0] for a in args])
            a, b = [
                sg * (ch.A * ch.R**2 * (r * score / ch.sigma**2 + ch.mu) + ch.corr)
                for r, (_, score, sg) in zip(replies, args)
            ]
            for i, u in enumerate((a * b, a * b * z / sq, a * a)):
                sums[i] += u
                sqs[i] += u * u
        for i, y in enumerate((true[3], true[4])):
            dev = abs(sums[i] - n * y) / sqrt(max(1.0e-30, sqs[i] - sums[i] ** 2 / n))
            close("pair_studentized", dev, 10.0)
        check(sums[2] / n > true[3] + 1.0, "single-probe variance control")
        counts["single_probe_detected"] += 1
        counts["raw_pairs"] += n

    # Dense symmetric two-by-two matrices are stored in (11,12,22) order.
    I = (1.0, 0.0, 1.0)
    ZERO = (0.0, 0.0, 0.0)

    def add(A, B, t=1.0):
        return tuple(a + t * b for a, b in zip(A, B))

    def scale(A, t):
        return tuple(t * a for a in A)

    def mv(A, v):
        return A[0] * v[0] + A[1] * v[1], A[1] * v[0] + A[2] * v[1]

    def rank(v):
        return v[0] * v[0], v[0] * v[1], v[1] * v[1]

    def pair(A, B):
        return A[0] * B[0] + 2 * A[1] * B[1] + A[2] * B[2]

    def tr(A):
        return A[0] + A[2]

    def eig(A):
        m = tr(A) * 0.5
        s = hypot(A[0] - m, A[1])
        return m - s, m + s

    def inv(A):
        a, b, c = A
        return scale((c, -b, a), 1 / (a * c - b * b))

    def sandwich(A, B):
        x, y = A[:2], A[1:]
        return dot(x, mv(B, x)), dot(x, mv(B, y)), dot(y, mv(B, y))

    def expm(A):
        lo, hi = eig(A)
        if hi - lo < 1.0e-14:
            return scale(I, exp(lo))
        return add(scale(I, exp(lo)), add(A, I, -lo), (exp(hi) - exp(lo)) / (hi - lo))

    def matrix_path(rng, k=32):
        def fresh():
            angle = rng.random() * pi
            return add(
                scale(I, rng.uniform(0.125, 0.4)),
                rank((cos(angle), sin(angle))),
                10 ** rng.uniform(-1.0, 2.0),
            )

        G = fresh()
        D = I
        U = inv(G)
        V = inv(add(G, I))
        spent = ZERO
        b = 1 / 1024
        c = b / 32
        for i in range(k):
            u0, u = [(rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(2)]
            K = inv(add(D, U))
            v = times(mv(K, u), 1 / (1 + sqrt(1 + dot(u, mv(K, u)))))
            z = mv(U, v)
            A = add(scale(spent, c), V, -b)
            P = expm(A)
            Q = scale(sandwich(V, P), b)
            D = add(add(D, rank(u), 2), rank(u0), 2)
            spent = add(spent, rank(z))
            newG = fresh()
            newV = inv(add(newG, inv(D)))
            delta = add(newG, G, -1)
            mark = tr(P) + pair(Q, delta)
            new = tr(expm(add(scale(spent, c), newV, -b)))
            check(new <= mark + 2.0e-11 and mark >= 0, "matrix mark", new, mark)
            check(tr(P) - pair(Q, G) > 0, "low-child mark")
            if abs(P[1] * (V[0] - V[2]) - V[1] * (P[0] - P[2])) > 1.0e-10:
                counts["noncommuting"] += 1
            counts["matrix_resets"] += 1
            G, U, V = newG, inv(newG), newV
        counts["matrix_paths"] += 1

    def fourier_price(rng):
        """Check the complete vector price against a second calculation of
        the tilted tangent and unreset marks in an oblique 2D chart.
        F(y)=y'Ky/2 - sum amp*cos(a'y+b). Its Hessian is positive by norm."""
        K = (1.38, 0.19, 1.17)
        waves = [
            ((1.25, 0.74), rng.random() * 4.0, 0.19),
            ((-0.63, 1.42), rng.random() * 5.0, 0.16),
        ]
        check(eig(K)[0] > sum(dot(u, u) * c for u, b, c in waves), "Fourier PSD")
        nd = nodes(2, 0.73)
        eta = nd[0][0] / 4
        M = (rng.uniform(-2, 2), rng.uniform(-2, 2))
        S = (0.14, -0.056, 0.19)
        Q = (0.39, -0.29, 1.4)
        q = (0.63, -0.71)
        ew, gw = 13.0, 0.8
        fq = dot(q, mv(K, q)) / 2 - sum(c * cos(dot(u, q) + b) for u, b, c in waves)
        # Matrix cosine series of the conditional residual. The two factors
        # share V, so their averaged dot product uses sum AND difference waves.
        terms = []
        for u, b, c in waves:
            r2 = dot(u, u)
            terms.append(((0.0, 0.0), b, scale(rank(u), c * exp(-0.5 * r2))))
            for t, _, _, l in nd:
                terms.append(
                    (
                        times(u, t),
                        b,
                        scale(rank(u), -l * c * exp(-0.5 * (1 - t * t) * r2)),
                    )
                )
        pairs = []
        for u, b, A in terms:
            for v, e, D in terms:
                for sign in (1, -1):
                    pairs.append((plus(u, v, sign), b + sign * e, 0.5 * pair(A, D)))

        def evaluate(x, H):
            G = ZERO
            b0 = dq = de = (0.0, 0.0)
            tang = energy = 0.0
            for t, w, g, _ in nd:
                m, C = times(x, t), add(I, H, -t * t)
                mat = K
                hy = mv(K, m)
                lval = fq + 0.5 * (dot(m, mv(K, m)) + pair(K, C)) - dot(q, mv(K, m))
                for u, b, c in waves:
                    var = dot(u, mv(C, u))
                    a = dot(u, m)
                    h = c * exp(-0.5 * var)
                    co, si = cos(a + b), sin(a + b)
                    mat = add(mat, rank(u), h * co)
                    hy = plus(hy, u, h * (a * co - var * si))
                    lval += h * ((a - dot(q, u)) * si + (1 + var) * co)
                    dq = plus(dq, u, -w * h * si * t * dot(u, mv(Q, u)))
                G = add(G, mat, w)
                b0 = plus(b0, hy, t * g)
                tang += g * lval
            C = add(I, H, -1)
            for u, b, c in pairs:
                k = c * exp(-0.5 * dot(u, mv(C, u)))
                energy += k * cos(dot(u, x) + b)
                de = plus(de, u, -k * sin(dot(u, x) + b))
            check(tang >= -1.0e-9 and energy >= -1.0e-9, "nonnegative potentials")
            return tang + ew * energy + gw * pair(Q, G), G, b0, de, dq

        # First obtain the parent G, then recompute the price contraction
        # and the old affine value with the resulting parent Q.
        G = evaluate(M, S)[1]
        U = inv(G)
        D = (1.71, 0.24, 1.19)
        V = inv(add(G, inv(D)))
        Q = scale(sandwich(V, expm(add(scale(S, 1 / 32), V, -1))), 0.03)
        old, G, b0, de, dq = evaluate(M, S)
        u = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
        uu = mv(inv(add(D, U)), u)
        v = times(uu, 1 / (1 + sqrt(1 + dot(u, uu))))
        B, L = 3.0, 9.0
        w = times(mv(U, v), 1 / B)
        nextS = add(S, rank(w))
        check(eig(nextS)[1] < 0.5, "2D covariance")
        c = times(mv(U, plus(plus(b0, de, ew), dq, gw)), 1 / (eta * HX))
        drift0 = -eta * HX / (B * L) * dot(v, plus(times(q, 1 / HX), c, -1))
        for m in (1, 2, 4, 8):
            drift1 = fsum(
                p
                * (1 + max(-1, min(z / L, 1)))
                * (evaluate(plus(M, w, z), nextS)[0] - old)
                for z, p in rule(m)
            )
            if abs(drift1 - drift0) < 5.0e-11:
                break
            counts["vector_refinements"] += 1
        close("vector_price", drift1 - drift0, 5.0e-11)
        L2 = 16.0
        drift2 = fsum(
            p * (1 + z / L2) * (evaluate(plus(M, w, z), nextS)[0] - old)
            for z, p in quadrature_rule(16)
        )
        close("positive_cubature_price", drift2 - drift0 * L / L2, 5.0e-11)
        counts["Jacobi price drifts"] += 1
        for vec, factor, key in (
            (de, ew, "missing_square_detected"),
            (dq, gw, "missing_mark_detected"),
        ):
            if abs(drift1 - (drift0 - factor * dot(w, vec) / L)) > 1.0e-7:
                counts[key] += 1
        counts["vector_drifts"] += 1

    def product_tree():
        """Adaptive, coupled stake choices with exact independent step coins."""
        states = {(F(1), F(1)): F(1)}
        for j in range(4):
            nxt = collections.defaultdict(F)
            for (x, y), prob in states.items():
                for public in [-1, 1]:
                    s = x * (1 if x < y else -1) * public / 3
                    t = y * (1 if y < 2 * x else -1) * public / 2
                    for i in [-1, 1]:
                        for k in [-1, 1]:
                            nxt[x + i * s, y + k * t] += prob / 8
            states = nxt
            check(
                sum(x * y * prob for (x, y), prob in states.items()) == 1,
                "product process",
            )
            check(
                sum(prob for (x, y), prob in states.items() if min(x, y) >= 2)
                <= F(1, 4),
                "product tail",
            )
            counts["coupled_states"] += len(states)
        check(
            sum((1 + F(i, 3)) * (1 + F(i, 2)) / 2 for i in [-1, 1]) > 1,
            "shared coin control",
        )

    def ray_ties():
        # Deliberately put the same kink at some queried midpoints. Use four
        # legal whole-batch rules and every chain length in a short range.
        for m in range(1, 41):
            for k in range(m):
                b = F(2 * k + 1, 2 * m)
                true = 1 - 2 * b
                for tie in (F(1), F(-1), F(0), F((-1) ** (m + k), 3)):
                    approx = (m - 1 - 2 * k + tie) / m
                    check(abs(approx - true) <= 2 * F(1, m), "midpoint tie")
                    counts["ray_ties"] += 1

    def guard_controls():
        # Construct actual sharp small-curvature states using a positive
        # Hessian bump. A low G must give a large conditional square.
        for n in (1, 2, 3, 4, 8):
            nd = nodes(n, 0.5)
            M, S = 14.0 / nd[0][0], 0.48

            def H(m, s):
                return sqrt(2 / (1 + s * s)) * exp(-0.5 * m * m / (1 + s * s))

            G = sum(b * H(t * M, sqrt(1 - t * t * S)) for t, b, _, _ in nd)
            E = 0.0
            for z, wt in rule(8):
                v = M + sqrt(1 - S) * z
                E += (
                    wt
                    * (1 - sum(c * H(t * v, sqrt(1 - t * t)) for t, _, _, c in nd)) ** 2
                )
            check(
                G < 0.25 and E > 0.9 and G + sqrt(E) >= 1 - 1.0e-9,
                "low curvature",
                G,
                E,
            )
            counts["low_guard_controls"] += 1

    algebra()
    product_tree()
    ray_ties()
    guard_controls()
    for j in range(paths):
        rng = random.Random(19000 + seed + j)
        drift(rng)
        fourier_price(rng)
        raw_pair(rng)
        for _ in range(8):
            matrix_path(rng)
        if j < 4:
            integrated(bool(j % 2), seed + j)
    check(
        counts["mixed_runs"] and counts["old_cut_updates"] and counts["noncommuting"],
        "insufficient exercised paths",
        counts,
    )
    check(
        counts["missing_square_detected"]
        and counts["missing_mark_detected"]
        and counts["independent_outer_detected"]
        and counts["reversed_bias_detected"]
        and counts["single_probe_detected"],
        "mutation control",
    )
    for key, val in sorted(worst.items()) if verbose else []:
        print("max %-28s %.9g" % (key, val))


def rotated_tests():
    """Rational rotations of diagonal SPD geodesics and rounded parent curvature.
    Along a fixed eigenbasis these dyadic powers are points of a geodesic
    for the affine-invariant metric. The algorithm uses Euclidean coordinates.
    """
    I = eye(2)

    def rot(x):
        f = (1 - x * x) / (1 + x * x)
        g = 2 * x / (1 + x * x)
        return [[f, -g], [g, f]]

    def frame(a, b, T):
        return mul(T, mul(diag([a, b]), transpose(T)))

    for k in (0, 1, 4, 10, 24, 52, 99):
        for r in (F(0), F(1, 7), F(1, 2), F(1, 2**25), F(999, 1000)):
            P = rot(r)
            O = rot(r + F(1, 3))
            M = 2**k
            require(mul(P, transpose(P)) == I, "orthogonal change")
            R = frame(F(M), F(1, M), P)
            require(mul(R, frame(F(1, M), F(M), P)) == I, "SPD inverse")
            G = add(R, I, F(1, 8))
            D = frame(F(1), F(M), O)
            J = inv(D)
            V = inv(add(G, J))
            for t in (F(0), F(1, 2**100), F(1, 3), F(2**90)):
                h = [t, -t / 2]
                u = mv(P, h)
                A = outer(u)
                S = inv(add(D, A, 2))
                L = mul(V, mul(sub(J, S), V))
                measured = add(G, outer([F(1, 3), F(2, 3)]), F(1, 2**90))
                K = inv(add(D, inv(measured)))
                z = mv(V, mv(J, u))
                require(
                    psd(add(scale(L, 9), outer(z), -1 / (1 + dot(u, mv(K, u))))),
                    "empirical column",
                )
                V0 = inv(add(measured, J))
                err = mv(sub(V, V0), mv(J, u))
                require(
                    dot(err, err) <= (1 + dot(u, mv(K, u))) * (F(192, 2**90)) ** 2,
                    "rounded resolvent",
                )
            # Floor, ceiling and interior eigenvalues. E and depletion have opposite signs.
            C = F(2**14)
            floor = F(1, 16)
            for x, y in ((floor, C), (floor, F(1)), (F(1, 2), C), (F(1), F(2))):
                P0 = frame(x, y, P)
                E = frame(F(1, 15) if x == floor else F(0), F(0), P)
                depletion = frame(F(0), F(1, 2) if y == C else F(0), P)
                Z = sub(scale(E, 16), scale(depletion, 1 / C))
                H = mul(inv(P0), mul(sub(add(I, E), depletion), inv(P0)))
                require(sub(mul(H, P0), inv(P0)) == Z, "spectral signs")
                require(
                    tr(mul(Z, sub(I, P0))) == 15 * tr(E) + (1 - 1 / C) * tr(depletion),
                    "spectral trace identity",
                )
                rotated = mul(R, P0)
                require(mul(inv(P0), inv(R)) == inv(rotated), "physical frame order")
    # Check precision and bias inequalities on a logarithmic scale.
    for h in [17, 20, 1000, 10**6]:
        lam = h**4
        require(130 * lam < (3800 - 3000 - 1) * lam * log(2), "settlement rounding")
        require(
            9 * (F(1, 32768) + 288 * F(1, 32768) ** 2) < F(1, 1024), "rank coefficients"
        )
        require(4 * F(1, 1024) ** 2 < F(1, 8192), "inverse coefficients")
        require(
            160000 - 2 * 48300 - 24000 > 20 and 300000 - 161000 > 1000,
            "sampling margins",
        )
        require(
            201 + (1 - 192000) / 2 < -30000 and 200 - 48000 < -30000, "clipping margins"
        )
        require(
            2 * (128 * lam) * 6 - 18 * lam - 2 * log(256 * lam, 2) > 1000 * lam,
            "Hermite root",
        )
        require(5 * sqrt(2) * 9 * sqrt(exp(1)) < 4096 / 32, "signed Taylor margin")



# ---------- Intrinsic geometry. All polygon and support calculations are exact. ----------

def point(*x):
    return tuple(F(t) for t in x)


def plus(x, y):
    return tuple(a+b for a, b in zip(x, y))


def times(x, a):
    return tuple(a*t for t in x)


def minus(x, y):
    return plus(x, times(y, -1))


def det2(x, y):
    return x[0]*y[1]-x[1]*y[0]


def hull(points):
    v = sorted(set(points))

    def half(q):
        out = []
        for x in q:
            while len(out) > 1 and det2(minus(out[-1], out[-2]), minus(x, out[-1])) <= 0:
                out.pop()
            out.append(x)
        return out[:-1]

    return tuple(half(v)+half(v[::-1]))


def edges(poly):
    return zip(poly, poly[1:]+poly[:1])


def area(poly):
    return sum(det2(x, y) for x, y in edges(poly))/2


def support(points, x):
    return max(dot(v, x) for v in points)


def normals(poly):
    # Unit right-hand sides. Used only for bodies with 0 strictly inside.
    rows = []
    for x, y in edges(poly):
        a, b = minus(y, x)
        u = point(b, -a)
        c = dot(x, u)
        require(c > 0, 'interior of polygon')
        rows.append(times(u, 1/c))
    return tuple(rows)


def difference(poly):
    return hull(minus(a, b) for a in poly for b in poly)


def line_pair(a, b, c, d):
    den = det2(a, c)
    if not den:
        return None
    return ((b*c[1]-a[1]*d)/den, (a[0]*d-b*c[0])/den)


@functools.lru_cache(maxsize=512)
def corners(rows):
    pts = set()
    for (v, h), (w, g) in itertools.combinations(rows, 2):
        x = line_pair(v, h, w, g)
        if x is not None and all(dot(y, x) <= r for y, r in rows):
            pts.add(x)
    return tuple(sorted(pts))


def rows_of(poly):
    return tuple((u, F(1)) for u in normals(poly))


def sum_body(a, b):
    return hull(plus(x, y) for x in a for y in b)


def quad2(rows, z, eta):
    # Exact projection onto a bounded polygon, possibly reduced to a line or a point.
    w = times(z, 1/eta)
    pts = list(corners(rows))
    if all(dot(w, v) <= r for v, r in rows):
        pts.append(w)
    for v, r in rows:
        if not dot(v, v):
            continue
        x = minus(w, times(v, (dot(w, v)-r)/dot(v, v)))
        if all(dot(x, y) <= h for y, h in rows):
            pts.append(x)
    f = lambda x: dot(z, x) - eta*dot(x, x)/2
    opt = max(pts, key=f)
    require(all(dot(minus(w, opt), minus(x, opt)) <= 0 for x in corners(rows)),
            'polygon optimizer certificate')
    return f(opt), opt


def charts_and_perspectives():
    polys = [
        [(-2, -2), (4, -2), (-2, 4)],
        [(-1, -1), (-1, 1), (1, 1), (1, -1)],
        [(-3, -2), (2, -2), (8, 0), (4, 1), (-3, 3)],
        [(-1, -1), (1, -1), (10**9, 0), (1, 1), (-1, 1)],
    ]
    shifts = [(0, 0), (19, -31), (10**22, -10**30)]
    # Includes a thin, strongly sheared chart and a reversed orientation.
    transforms = [((1, 0), (0, 1)), ((1, 10**8), (1, 10**8+1)),
                  ((F(1, 10**12), 0), (3, -10**12))]
    for spec in polys:
        raw = hull(point(*x) for x in spec)
        D = difference(raw)
        base = rows_of(raw)
        S = hull(corners(base+tuple((times(v, -1), h) for v, h in base)))
        require(area(D) <= 16*area(raw), 'difference body volume')
        if 4*area(S) < area(raw):
            counts['arbitrary center failure detected'] += 1
        # A guaranteed center can be very far from the coordinate origin.
        center = times(sum_vectors(raw), F(1, len(raw)))
        moved = tuple(minus(x, center) for x in raw)
        newrows = rows_of(moved)
        core = hull(corners(newrows+tuple((times(v, -1), h) for v, h in newrows)))
        require(4*area(core) >= area(raw), 'core at chosen center')
        require(max(support(normals(D), times(x, 2)) for x in core) <= 1,
                'twice core in D')
        require(area(sum_body(D, tuple(times(x, F(1, 2)) for x in core))) <=
                F(25, 16)*area(D), 'packing numerator')
        for T, shift in zip(transforms, shifts):
            y = [plus(mv(T, x), point(*shift)) for x in raw]
            require(area(hull(y)) == abs(det2(*T))*area(raw), 'affine volume')
            triangle = list(y[:3])

            def bary(x):
                u, v = minus(triangle[1], triangle[0]), minus(triangle[2], triangle[0])
                w = minus(x, triangle[0])
                a, b = det2(w, v)/det2(u, v), det2(u, w)/det2(u, v)
                return 1-a-b, a, b

            def vol():
                return abs(det2(minus(triangle[1], triangle[0]), minus(triangle[2], triangle[0])))

            for _ in range(32):
                gain, j, x = max((abs(w), j, x) for x in y for j, w in enumerate(bary(x)))
                if gain <= 2:
                    break
                old = vol()
                triangle[j] = x
                require(vol() == gain*old, 'simplex exchange')
            require(gain <= 2, 'replacement bound')
            def chart(x):
                z = tuple(t-F(1, 3) for t in bary(x)[1:])
                return tuple((t+sum(z)/2)/12 for t in z)
            p = hull(chart(x) for x in y)
            facets, dual = normals(p), normals(difference(p))
            H = 36
            require(all(dot(v, v) <= 1 for v in p) and all(dot(v, v) <= H**2 for v in facets),
                    'inner and outer balls')
            # A convex max of affine pieces, including a large additive baseline.
            off = 10**180
            planes = [(v, F(-i % 3, 7)) for i, v in enumerate(dual)]
            def loss(x):
                return off+max(dot(v, x)+b for v, b in planes)

            @functools.lru_cache(None)
            def extension(x):
                r = max(F(1), support(facets, x))
                z = times(x, 1/r)
                fz = loss(z)-loss(point(0, 0))
                e = r*(2+fz)
                require(support(facets, z) <= 1 and support(dual, z) <= 1,
                        'radial feasibility')
                require(1 <= 2+fz <= e <= 3*r, 'perspective gap transfer')
                for extra in [F(1, 4096), F(9)]:
                    value = (r+extra)*(2+loss(times(x, 1/(r+extra)))-loss(point(0, 0)))
                    require(value >= e, 'monotone multiplier')
                return e

            grid = set(p) | {point(F(i, 16), F(j, 16))
                             for i, j in itertools.product(range(-3, 4), repeat=2)}
            for x, z in itertools.combinations_with_replacement(sorted(grid), 2):
                mid = times(plus(x, z), F(1, 2))
                ex, ez = extension(x), extension(z)
                require(2*extension(mid) <= ex+ez, 'perspective convexity')
                dx = minus(x, z)
                require((ex-ez)**2 <= (5*H)**2*dot(dx, dx), 'perspective Lipschitz')
                require(abs(loss(x)-loss(z)) <= support(dual, dx), 'difference norm')
            for u in p:
                for M in (1, 2, 5, 12, 21):
                    lo = hi = 0
                    for j in range(M):
                        x = times(u, F(2*j+1, 2*M))
                        require(support(facets, x) < 1, 'strict interior')
                        choices = [dot(v, u) for v, b in planes if off+dot(v, x)+b == loss(x)]
                        lo += min(choices)
                        hi += max(choices)
                    true = M*(loss(u)-loss(point(0, 0)))
                    require(true-2 <= lo <= hi <= true+2, 'ray extremes on polygon')
            extension.cache_clear()


def sum_vectors(vectors):
    return tuple(map(sum, zip(*vectors)))


def planar_quotients():
    tri = [point(-2, -2), point(4, -2), point(-2, 4)]
    slopes = [point(0, 0), point(1, 2), point(10**7, -3), point(F(-1, 2), 1)]
    dirs = sorted(set(point(i, j) for i in range(-4, 5) for j in range(-4, 5) if i or j))
    for shear in slopes:
        # The third coordinate is in [-w,w]. P(x,z)=x+shear*z/w.
        w = F(1, 10**9)
        K = hull(plus(x, times(shear, z/w)) for x in tri for z in (-w, w))
        D = difference(K)
        V = hull(normals(D))
        require(all(dot(v, v) <= 1 for v in normals(K)), 'projected ball')
        require(all(4*dot(v, v) <= 1 for v in V), 'dual radius')
        for e in dirs:
            height = support(D, e)
            expect = support(tri, e)+support(tri, times(e, -1))+2*abs(dot(e, shear))
            require(height == expect, 'product projection support')
            end = times(e, 1/height)
            require(support(D, end) == 1, 'projected primal and polar')
            u = point(-e[1], e[0])
            section = tuple((x, F(1)) for x in D)+((u, F(0)), (times(u, -1), F(0)))
            require(set(corners(section)) == {end, times(end, -1)}, 'section endpoints')
            for z in [point(1, -3), point(10**35, -10**35)]:
                require(support(corners(section), z) == abs(dot(e, z))/height,
                        'quotient gauge identity')
            for v in V:
                proj = times(e, dot(e, v)/dot(e, e))
                if support(D, proj) > 1:
                    counts['unsafe dual projection detected'] += 1
        rows = tuple((x, F(1)) for x in D)
        eta = F(3, 17)
        caps = [(point(3, 1), F(1, 57)), (point(1, -2), F(1, 87))]
        for cap in [[], caps, [(point(1, 1), F(0))]]:
            allowed = rows+tuple((times(v, s), r) for v, r in cap for s in (1, -1))
            for z in dirs[::4]+[point(0, 0), point(10**42, 10**42+1)]:
                old, v = quad2(allowed, z, eta)
                for dx in [times(x, F(1, 100003)) for x in D[:2]]+[point(0, 0)]:
                    new, v1 = quad2(allowed, plus(z, dx), eta)
                    dist = support(V, dx)
                    dv = minus(v1, v)
                    require(eta*dot(dv, dv) <= dot(dv, dx) <= 2*dist and
                            abs(new-old) <= dist, 'intrinsic optimizer stability')
                # A redundant slab is harmless even with other active constraints.
                e = point(v[1], -v[0]) if dot(v, v) else point(1, -1)
                more = allowed+((e, F(1, 99)), (times(e, -1), F(1, 99)))
                require(quad2(more, z, eta) == (old, v), 'redundant slab exact optimum')
    require(counts['unsafe dual projection detected'] > 0, 'negative projection control')


def classical_constants():
    # Degree-one coefficient of the odd Chebyshev polynomial. Numeric checks
    # independently recover the differentiated interpolation rule.
    prev, curr = [1], [0, 1]
    for m in range(1, 98):
        if m % 2:
            require(abs(curr[1]) == m and sum(curr) == 1, 'Chebyshev derivative')
            nodes = [math.cos(j*math.pi/m) for j in range(m+1)]
            a = [(-1)**j*(0.5 if j in (0, m) else 1) for j in range(m+1)]
            denom = math.fsum(-x/y for x, y in zip(a, nodes))
            coeff = [-x/(y*y*denom) for x, y in zip(a, nodes)]
            require(abs(math.fsum(map(abs, coeff))-m) < 1e-9, 'numeric interpolation norm')
            for j in range(m+1):
                val = math.fsum(c*x**j for c, x in zip(coeff, nodes))
                require(abs(val-int(j == 1)) < 1e-9, 'numeric differentiated moment')
        nxt = [0]+[2*x for x in curr]
        for j, x in enumerate(prev):
            nxt[j] -= x
        prev, curr = curr, nxt
    # Rational finite table for the trace and dual covariance identities.
    rng = Random(43445)
    for _ in range(50):
        M = gram(rng, 3, F(1, 5))
        u, v = vec(rng, 3), vec(rng, 3)
        require(dot(mv(transpose(inv(M)), u), mv(M, v)) == dot(u, v),
                'pairing is affine invariant')
        p = [F(rng.randint(1, 10)) for i in range(3)]
        p = [x/sum(p) for x in p]
        # Hessian of the smooth maximum, tested on a general covariance.
        X = gram(rng, 3, F(1))
        L = tr(mul(sub(diag(p), outer(p)), X))
        R = sum(p[i]*p[j]*(X[i][i]+X[j][j]-2*X[i][j])
                for i in range(3) for j in range(3))/2
        require(L == R >= 0, 'Gaussian comparison contraction')
    for level in list(range(64, 200))+[256, 1024, 4096, 16384]:
        odd = level+(1-level % 2)
        require(4*odd <= 8*level and (8*level**3)**2 <= 1 << level, 'distortion contraction')
        require((1 << level) <= 1 << odd, 'tail bound')
    require(F(128, 64**2)*F(4, 3) == F(1, 24), 'iteration sum')
    # exp(1/24)<2. The packing factor and all scale changes are included.
    require(2*2*(2**64+1) <= 2**70 and 2*2*2 <= 2**70, 'simultaneous covers')
    require(F(5, 2)*4*2 == 20 < 32 and 2**70*20 <= 2**75, 'difference cover')
    # Reference calculation for the projection without spectral restrictions.
    R = 1 << 160
    p = F(1, R-1)
    require(2*p*p < 1 and 2/(1+1/(4*p*p)) <= (3*p)**2 and 3*p <= F(8, R),
            'plane tail estimate')
    require(2**140*8 < R and R*2**(75*6) == 2**610 and F(1, 48*2**610) > F(1, 2**620),
            'support reserve')
    # Auxiliary comparison only: one application instead of the iteration in Appendix B.
    # The odd expansion of 2*atanh(1/3) gives positive lower bounds on log(2).
    log2_lo = 2*sum(F(1, j*3**j) for j in range(1, 10, 2))
    require(185*log2_lo > 128 and 20*2**185 <= 2**190,
            'one application covering counts')
    require((2**185)**2*8 < 2**400 and 2**400*2**(190*6) == 2**1540
            and 48*4*2**1540 < 2**1550, 'one application projected support')
    for M in (1, 3, 65, 257, 4097, 65537):
        b = F(1, M*2**1550)
        for h in (2, 3, 31, 2**50):
            t = b*b/(h+F(1, 3))
            depth = b*b//t
            B, C, r, q, s = schedule(b, t)
            require(depth == h and t <= b/64 and (2*B+C)*t*(depth-1) <= 176
                    and b*b >= depth*t and F(3, 4) <= r < 1 and 0 < s < r,
                    'one application depth and gap')
    for d in range(2, 2049):
        m, l = d//2, d-d//2
        k = (m+1)//2
        require(m <= l and d <= 6*k and 2*k >= m and
                m*(m+2) <= 3*m*m, 'projected dimension')
        # Use sqrt(1/2) > 1/2 and E[Z^2] = m(m+2) for Z = ||G||^2.
        require(F(m*m, 4*m*(m+2)) >= F(1, 12) and
                F(k, m)*F(1, 2)*F(m*m, 4*m*(m+2)) >= F(1, 48),
                'radial and projected moments')
    # Mid-slice product inequality in the volume argument.
    for x, y, s, t in itertools.product([F(1, 13), F(1), F(5), F(21)], repeat=4):
        require(x*y*((s/x+t/y)/2)**2 >= s*t, 'slice change of variables')
    # Directly examine sections of a square and octagon. This tests the
    # midpoint-volume argument for translated pieces in (B.4).
    C = hull([point(3*i, 2*j) for i, j in itertools.product([-1, 1], repeat=2)])
    U = hull([point(s*x, t*y) for x, y in [(1, 2), (2, 1)]
              for s, t in itertools.product([-1, 1], repeat=2)])
    Z = hull([point(1, 0), point(-1, 0), point(0, 2), point(0, -2)])
    ref = sum_body(hull(corners(rows_of(C)+rows_of(U))), Z)
    for i, j in itertools.product(range(-7, 8), range(-6, 7)):
        y = point(F(i, 2), F(j, 2))
        cut = rows_of(C)+tuple((v, h+dot(v, y)) for v, h in rows_of(U))
        W = sum_body(hull(corners(cut)), Z)
        mid = tuple(times(x, F(1, 2)) for x in difference(W))
        require(area(W) <= area(mid) <= area(ref) and
                all(support(normals(ref), x) <= 1 for x in mid), 'translated volume piece')


def schedule(b, t):
    B = 16/b
    C = 8*(1+B)/b
    r = 1-B*t
    q = 1/(1+C*t)
    return B, C, r, q, r*q


def scalar_tests():
    # The actual (very small) worst-body constant is included. All powers
    # here are exact, including tests for q close to zero and close to one.
    for b in [F(1, 2**620), F(1, 2**20), F(1, 4), F(1, 2)]:
        eta = delta = b/8
        for t in [b/64, b/1000, b*b/512, b**3/2**15]:
            B, C, r, q, s = schedule(b, t)
            require(F(3, 4) <= r < 1 and 0 < s < r and
                    1+eta/2+delta <= 2 and b-eta/2-t-delta >= b/2,
                    'finite schedule and visible mean')
            require(t/(1-r) == b/16 < delta and 1-r*r >= t, 'infinite comparator tail')
            n = 8
            raw = sum(r**(2*i) for i in range(n))
            require(raw <= min(n, 1/t) and raw*(1-r*r) == 1-r**(2*n),
                    'geometric variance')
            wN = s**(n-1)  # Normalized by A.
            rho = eta*r**(n-1)*t*t/128
            require(rho/r**(n-1)<b/16 and (b*wN/2-b*wN/16)/2 > b*wN/8,
                    'smoothing and strict perturbation')
            for R in (F(2), 1/t, 1/t**2):
                rad = eta*r**(n-1)*max(t*t, t/R)/128
                require((4*rad <= eta*t*t*r**(n-1)/32 or
                         2*R*rad <= eta*r**(n-1)*t/64) and
                        4*rad < b*t*r**(n-1)/8, 'projected radius reserve')
            require((b*wN/2-b*wN/16)/16 > b*wN/64, 'dilation gap')
            for i in range(n):
                require(4*rho/(eta*r**i) <= t*t/32 and s**i/r**i <= 1,
                        'intrinsic neighborhood reserve')
                require(sum(t*r**k for k in range(1, n-i)) <= b/16, 'comparator per term')
                for k in range(1, n-i):
                    for value in [b/2, b, F(1), F(10**100)]:
                        future = q**k*(value+2*t+2*(1-r**k))
                        gap = value-future
                        require(1-r**k <= k*B*t and (q**(-k)-1)*value >= 4*(1+B)*k*t
                                and gap >= value*(1-q**k)/2 >= b*t/8
                                and s**i*gap > 4*rho*q**i,
                                'future score at arbitrary magnitude')
            c = b/256
            H = 2*B+C
            kappa = min(1/(8*H), (c/128)**2)
            # exp(-1/8)>=7/8, derivative >=3/8 for z>=0.
            require((7*c/8)**2 > 2*32**2*kappa and kappa*H <= F(1, 8)
                    and F(7, 8)-F(1, 2) > 0, 'logarithmic inversion')
    for d in (1, 2, 17, 10**20):
        tau = F(1, 32*d)
        for dist in (4*tau, 8*tau, F(1), F(10**50)):
            require(-dist/4 + F(3,4)*(dist-2*tau) >= dist/8 > 0
                    and 4*tau < F(1,4*d), 'interior minimizer penalty')
    for d, Q in itertools.product([1, 2, 4, 5, 32, 100, 10**6, 10**20],
                                  [1, 4, 10**8, 10**25]):
        require(F(4*(Q+1)*d**3, 10000*(Q+1)*d**4)+F(1, 1024) < F(1, 100)
                and F(256, 8) > (F(22, 7))**2, 'conditional union')
        H = 4*d*d*(d+1)
        for eps in [F(1, 2), F(7, 11*d), F(1, d*d)]:
            bar = F(1, 2**((eps.denominator-1)//eps.numerator).bit_length())
            t = bar/(20*H)
            delta = F(1, 2**((t.denominator-1)//t.numerator).bit_length())
            require(eps/(80*H) < delta <= eps/(20*H) and 5*H*delta+eps/8 <= eps/2,
                    'dyadic subproblem')
            X = 2*d/eps
            require(2*d/delta <= 80*X**4 and 80*2**17 < 2**24 and
                    2*162000 == 324000, 'uniform polynomial width')
    require(4*2**(30+48300) < 2**(300000-30000) and
            162000+300020+5 < 470000 and 300010-100000-162000>2000, 'nested error and count')
    require(2**10 > 16 and 300010-300000 >= 10, 'ray precision margin')
    for alpha in (F(1, 10), F(1, 4), F(251, 1000), F(1), F(10)):
        for j in range(2, 30):
            # log2 d=2^j; proxy log d by this bit scale. Test the log term,
            # threshold and change of exponent without constructing d itself.
            D = 2**j
            z = (alpha-F(1, 4))*D+F(j, 4)
            if alpha == F(1, 4):
                require(z == F(j, 4) and 1+z <= 2**(j//2), 'boundary dimension law')
            if alpha < F(1, 4) and j >= 5:
                require(z < 0, 'coarse dimension law')
            if alpha > F(1, 4):
                require(z >= (alpha-F(1, 4))*D > 0, 'high accuracy dimension law')


def capped_l1(z, eta, caps):
    """Exact support maximization in a half l1 ball with coordinate slabs.

    Return (optimal value, unique maximizer). Breakpoints solve the one
    scalar KKT equation; verify the multiplier directly before returning.
    """
    def profile(lam):
        return tuple(min(c, max(F(0), (abs(x)-lam)/eta)) for x, c in zip(z, caps))
    lam = F(0)
    half = F(1, 2)
    if sum(profile(lam)) > half:
        breaks = sorted({F(0)} | {abs(x) for x in z} |
                        {abs(x)-eta*c for x, c in zip(z, caps) if abs(x) > eta*c})
        for left, right in zip(breaks, breaks[1:]):
            u, v = sum(profile(left)), sum(profile(right))
            if u >= half >= v and u > v:
                lam = left+(u-half)*(right-left)/(u-v)
                break
    a = profile(lam)
    require(lam >= 0 and sum(a) <= half and lam*(sum(a)-half) == 0
            and all(0 <= x <= c for x, c in zip(a, caps)), 'slab KKT certificate')
    v = tuple(x if y >= 0 else -x for x, y in zip(a, z))
    return dot(v, z)-eta*dot(v, v)/2, v


def exact_transcripts():
    """Exercise (9)-(12) and the raw gap before smoothing on all 16 sign choices.

    Toy deterministic tests of sufficient events, not samples from the
    high-dimensional lower-bound distribution. Divide all locations and
    values by A to keep comparisons rational.
    """
    m, N = 8, 4
    b, t = F(1, 4), F(1, 2**14)
    eta = delta = b/8
    _, _, r, q, s = schedule(b, t)
    rho = eta*r**(N-1)*t*t/128
    zero = (F(0),)*m
    for signs in itertools.product([-1, 1], repeat=N):
        hs = [times(tuple(eye(m)[i]), signs[i]) for i in range(N)]
        u = sum_vectors([times(hs[i], r**i) for i in range(N)])

        def term(l, y, end, self_cap=False):
            z = minus(times(y, 1/r**l), hs[l])
            cap = tuple(F(0) if j < l else
                        t if (l < j < end or (self_cap and j == l)) else F(1, 2)
                        for j in range(m))
            value, v = capped_l1(z, eta, cap)
            return s**l*(value-delta), v

        require(all(term(l, u, N)[0] <= 0 for l in range(N)), 'comparison at sum')
        # Keeping the current slab in its own score destroys the gap.
        require(term(0, zero, N)[0] > b/2 and term(0, zero, N, True)[0] < 0,
                'self slab mutation rejected')
        for i in range(N):
            for size in (F(0), F(1, 3), F(20), F(10**70)):
                y = tuple(signs[j]*size*(j+1) if j < i else F(0) for j in range(m))
                # Current relaxed optimizer and each older optimizer see
                # no missing slab at this prefix-generated point.
                for l in range(i+1):
                    _, v = term(l, y, i)
                    require(all(abs(dot(v, hs[j])) <= t/2
                                for j in range(max(i, l+1), N)), 'omitted slab margin')
                    if l < i:
                        active = sum(abs(dot(v, hs[j])) == t for j in range(l+1, i))
                        if active >= 2:
                            counts['multiple active earlier slabs'] += 1
                same = []
                for j in range(i, N):
                    z = minus(times(y, 1/r**i), hs[j])
                    cap = tuple(F(0) if a < i else F(1, 2) for a in range(m))
                    same.append(capped_l1(z, eta, cap)[0])
                require(len(set(same)) == 1 and same[0]-delta >= b/2, 'common prefix comparison')
                for step in [zero, (4*rho,)*m, tuple(4*rho*(-1)**j for j in range(m)),
                             times(hs[-1], -4*rho)]:
                    x = plus(y, step)
                    full = [term(l, x, N) for l in range(N)]
                    partial = [term(l, x, i) for l in range(i+1)]
                    require(partial == full[:i+1], 'exact retained value and slope')
                    if i+1 < N:
                        require(all(full[i][0]-full[j][0] >= b*t*s**i/8-4*rho*q**i > 0
                                    for j in range(i+1, N)), 'nonempty future comparisons')
                    else:
                        counts['terminal cases without a future'] += 1
                    require(max([F(0)]+[v for v, _ in full]) ==
                            max([F(0)]+[v for v, _ in partial]), 'full prefix agreement')
                    if i == N-1:
                        require(full[i][0] >= s**i*b/2-2*rho, 'last output gap')
        # A failed old-slab test really can change the answer.
        leak = times(hs[1], 4)
        require(term(0, leak, 1)[0] > term(0, leak, N)[0],
                'missing old constraint detected')
    require(counts['multiple active earlier slabs'] > 0, 'active-slab coverage')
    require(counts['arbitrary center failure detected'] > 0, 'center control')


def simplex_transcripts():
    """Nonorthogonal hidden columns on an asymmetric 4-simplex.

    K' = {x_i >= -1, sum x_i <= 2} contains B_4. Its difference polar
    has max(0,v_i) - min(0,v_i) <= 1/6. Locations are divided by A.
    These columns exercise the deterministic comparisons, not the tails.
    """
    zero = point(0, 0, 0, 0)
    b, t = F(1, 8), F(1, 2048)
    eta = delta = b/8
    _, _, r, q, s = schedule(b, t)
    rho = eta*r*t*t/128
    e = F(1, 6)

    def gauge(x):
        return (sum(map(abs, x))+abs(sum(x)))/12

    def certificate(z, v, h=zero, multiplier=F(0)):
        # A multiple of h is the equality-constraint normal. Optimality
        # follows from exact equality with the unconstrained dual support.
        w = minus(minus(z, times(v, eta)), times(h, multiplier))
        require(max(v+(F(0),))-min(v+(F(0),)) <= e and dot(v, h) == 0
                and dot(w, v) == gauge(w), 'simplex projection certificate')
        return dot(z, v)-eta*dot(v, v)/2

    for i, j in itertools.product((-1, 1), repeat=2):
        h1 = times(point(4, 6, 0, 0), F(i, 8))
        h2 = times(point(2, -2, 4, 4), F(j, 8))
        require(dot(h1, h1) <= 1 and dot(h2, h2) <= 1 and abs(dot(h1, h2)) == F(1, 16)
                and all((x*16/t).denominator == 1 for x in h1+h2), 'nonorthogonal columns')
        a = certificate(times(h1, -1), point(-i*e, -i*e, 0, 0))
        u = certificate(times(h2, -1), point(-j*e, 0, -j*e, -j*e))
        require(abs(a-u) <= t and min(a, u)-delta >= b/2, 'simplex common score')
        # The comparator has Euclidean norm below 32*sqrt(1+r^2)
        # and the first tail costs at most rt. Term two sees only h1.
        comp = plus(h1, times(h2, r))
        require(dot(comp, comp) <= 1024*(1+r*r) and r*t < delta and
                minus(times(comp, 1/r), h2) == times(h1, 1/r), 'simplex comparator')
        for c in (F(0), F(1, 3), F(1), F(3), F(10**90)):
            for dir0 in (zero, point(5, -6, 4, 1), point(-3, 1, -7, 2), h1, h2):
                step = times(dir0, rho)
                y = plus(times(h1, c), step)
                z1 = minus(y, h1)
                if c == 1:
                    v1 = times(z1, 1/eta)
                else:
                    sign = i if c > 1 else -i
                    v1 = tuple(sign*min(e, max(F(0), sign*x/eta)) for x in z1)
                old = certificate(z1, v1)-delta
                require(gauge(step) <= 2*rho and abs(dot(v1, h2)) <= t/2,
                        'simplex old optimum survives')
                z2 = minus(times(y, 1/r), h2)
                v2 = point(0, 0, -j*e, -j*e)
                new = s*(certificate(z2, v2, h1, c/r-F(3*i*j, 4))-delta)
                require(new >= b*s/2-2*rho*q, 'simplex annihilating score')
                if c == 0:
                    require(old-new >= b*t/8-4*rho > 0, 'simplex future suppressed')


def six_dimensional_simplex():
    """KKT certificates with nonorthogonal columns and a binding retained slab."""
    from itertools import product

    def test(p):
        if not p:
            raise ArithmeticError("certificate failed")


    def scale(a, x):
        return tuple(a * c for c in x)


    def add(*vs):
        return tuple(map(sum, zip(*vs)))


    def dot(v, w):
        return sum(a * b for a, b in zip(v, w))


    def sub(x, y):
        return add(x, scale(-1, y))


    def sg(t):
        return (t > 0) - (t < 0)


    def gauge(x):
        return (sum(map(abs, x)) + abs(sum(x))) / 18


    z = (F(0),) * 6
    e = F(1, 9)
    b = F(1, 16)
    t = F(1, 8192)
    eta = delta = b / 8
    r = 1 - 16 * t / b
    q = 1 / (1 + 8 * (1 + 16 / b) * t / b)
    s = r * q
    hs = [
        scale(F(1, 8), p)
        for p in [(6, 4, 0, 0, 0, 0), (2, -2, 6, 2, 0, 0), (2, -2, 0, 0, 6, 2)]
    ]
    vs = [tuple(e if i // 2 == j else F(0) for i in range(6)) for j in range(3)]
    ct = Counter()


    def cert(x, v, eqs=(), slabs=()):
        """Check primal feasibility, complementarity and stationarity by exact support."""
        # K' is the shift of 9 times the coordinate simplex. Enumerate all differences of vertices.
        vertices = [z] + [tuple(F(9 * int(j == i)) for j in range(6)) for i in range(6)]
        test(all(dot(v, sub(a, c)) <= 1 for a in vertices for c in vertices))
        w = sub(x, scale(eta, v))
        for h, multiplier in eqs:
            test(dot(v, h) == 0)
            w = sub(w, scale(multiplier, h))
        for h, multiplier in slabs:
            y = dot(v, h)
            test(abs(y) <= t and multiplier * y == abs(multiplier) * t)
            if multiplier:
                ct["nonzero slab multipliers"] += 1
            w = sub(w, scale(multiplier, h))
        test(dot(w, v) == gauge(w))
        ct["exact KKT certificates"] += 1
        return dot(x, v) - eta * dot(v, v) / 2


    for i, j, k in product((-1, 1), repeat=3):
        cols = [h, u, v] = [scale(sign, d) for sign, d in zip((i, j, k), hs)]
        test(all(dot(x, y) != 0 for x, y in product(cols, repeat=2)))
        test(all(dot(x, x) <= 1 for x in cols))
        # Divide positions and scores by A in (7) to keep all arithmetic rational.
        comp = add(h, scale(r, u), scale(r * r, v))
        test(dot(comp, comp) <= 1024 * (1 + r * r + r**4))
        for a in range(3):
            test(t * sum(r ** (j - a) for j in range(a + 1, 3)) < delta)
        ct["feasible comparators"] += 1
        for M in [F(3), F(10**20), F(10**90)]:
            for B in [F(2), F(10**25), F(10**88)]:
                for age, y in enumerate(
                    [z, scale(M, h), add(scale(M, h), scale(i * j * B, u))]
                ):
                    vals = []
                    x = sub(y, h)
                    # At stage three the first score keeps a binding second slab.
                    if age == 2:
                        opt = scale(i, add(vs[0], (0, 0, 6 * t / 5, 2 * t / 5, 0, 0)))
                        p = cert(x, opt, slabs=[(u, i * j * (B - 8 * eta * t / 5))])
                    else:
                        opt = scale((-i if not age else i), vs[0])
                        p = cert(x, opt)
                    for w in cols[max(1, age) :]:
                        test(abs(dot(w, opt)) <= t / 2)
                    vals.append(p - delta)
                    x = sub(scale(1 / r, y), u)
                    factor = (i * B / r if age == 2 else 0) - j
                    opt = scale(sg(factor), vs[1])
                    p = cert(x, opt, [(h, (M / r if age else 0) + i * factor * F(1, 2))])
                    test(dot(opt, v) == 0)
                    vals.append(s * (p - delta))
                    x = sub(scale(1 / (r * r), y), v)
                    opt = scale(-k, vs[2])
                    p = cert(
                        x,
                        opt,
                        [
                            (h, (M / (r * r) if age else 0) - i * k * F(1, 2)),
                            (u, i * j * B / (r * r) if age == 2 else 0),
                        ],
                    )
                    vals.append(s * s * (p - delta))
                    # Also check common-domain scores in the current relaxation.
                    visible = vals[age] / s**age
                    test(visible >= b / 2)
                    for a in range(age + 1, 3):
                        x = sub(scale(1 / r**age, y), cols[a])
                        sign = (i, j, k)[a]
                        if age == 0:
                            w = scale(-sign, add(vs[a], (e, 0, 0, 0, 0, 0)))
                            score = cert(x, w)
                        else:
                            score = cert(
                                x, scale(-sign, vs[a]), [(h, M / r - sign * i * F(1, 2))]
                            )
                        test(abs(score - delta - visible) <= 2 * t)
                        test(vals[age] - vals[a] >= 2 * t * s**2)
                        ct["future comparisons"] += 1
                    test(max([0] + vals) == max([0] + vals[: age + 1]))
                    ct["prefix agreements"] += 1
    require(ct == Counter({'exact KKT certificates': 864, 'nonzero slab multipliers': 72,
                           'feasible comparators': 8, 'prefix agreements': 216,
                           'future comparisons': 216}), 'oblique coverage')
    for key, val in ct.items():
        counts['six-simplex ' + key] += val


def linear_optimization_radii():
    """Check the alternative radial bracket independently against facet gauges."""
    from itertools import product
    counts = Counter()

    def check(p):
        if not p:
            raise ArithmeticError


    def dot(x, y):
        return sum(a * b for a, b in zip(x, y))


    def dif(x, y):
        return tuple(a - b for a, b in zip(x, y))


    def add(x, y):
        return tuple(a + b for a, b in zip(x, y))


    def scale(a, x):
        return tuple(a * b for b in x)


    def cross(x, y):
        return x[0] * y[1] - x[1] * y[0]


    def square(x):
        return dot(x, x)


    def run(K, H, y, xi):
        # CCW examples contain (1/H)B, lie in B. Use exact facets solely to audit the answer.
        pairs = list(zip(K, K[1:] + K[:1]))
        for a, b in pairs:
            check(
                square(a) <= 1
                and cross(a, b) > 0
                and square(dif(a, b)) <= cross(a, b) ** 2 * H**2
            )

        def gauge(y):
            return max(cross(y, dif(b, a)) / cross(a, b) for a, b in pairs)

        check(square(y) <= 1)
        exact = max(F(1), gauge(y))
        lo, hi = F(1), F(H)
        tau = xi / (8 * H * H)
        while hi - lo > xi:
            b = (lo + hi) / 2
            z = scale(1 / b, y)
            u = (F(0), F(0))
            seen = set()
            for k in range(2000):
                err = dif(u, z)
                if square(err) <= tau * tau:
                    hi = min(hi, b * (1 + H * tau))
                    counts["inner"] += 1
                    break
                s = min(K, key=lambda w: dot(w, err))
                v = dif(s, u)
                gap = -2 * dot(err, v)
                # A posteriori convexity gap allows stopping earlier than the universal iteration bound.
                if square(err) > gap:
                    check(gauge(z) > 1)
                    lo = b
                    counts["outer"] += 1
                    break
                check(square(v) > 0)
                eta = min(F(1), gap / (2 * square(v)))
                # Choose a dyadic near the line optimum, retaining the bound from 2/(k+2).
                opt = F(round(eta * (1 << 32)), 1 << 32)
                eta = min((opt, F(2, k + 2)), key=lambda g: square(add(err, scale(g, v))))
                u = add(u, scale(eta, v))
                # Accelerate on the small examples using segments and triangles of known feasible points.
                # Each candidate can only improve on the guaranteed conditional-gradient step.
                for a in seen:
                    if a == s:
                        continue
                    w = dif(a, s)
                    pos = max(0, min(1, dot(dif(z, s), w) / square(w)))
                    c = add(s, scale(pos, w))
                    u = min((u, c), key=lambda p: square(dif(p, z)))
                    det = cross(a, s)
                    if det:
                        al, be = cross(z, s) / det, cross(a, z) / det
                        if min(al, be) >= 0 and al + be <= 1:
                            u = z
                seen.add(s)
            else:
                raise ArithmeticError("example did not terminate")
            check(lo <= exact <= hi and gauge(scale(1 / hi, y)) <= 1)
        check(0 <= hi - exact <= xi)
        counts["returned"] += 1


    for verts, H in [
        ([(-1, -1), (3, -1), (-1, 3)], 4),
        ([(-2, -2), (2, -2), (3, 0), (1, 3), (-2, 1)], 4),
        ([(-1, -1), (2, -1), (2, 1), (-1, 1)], 4),
    ]:
        K = [tuple(F(v, 4) for v in w) for w in verts]
        for i, j in product(range(-8, 9), repeat=2):
            if i * i + j * j <= 64:
                run(K, H, (F(i, 8), F(j, 8)), F(1, 16))
    require(counts['returned'] == 591 and min(counts['inner'], counts['outer']) > 0,
            'linear optimization coverage')
    return counts


def gauge_control():
    # Proposition 5, dyadic intervals. Insert exactly the two recursive
    # linear pieces then compare all completions outside their common node.
    def pieces(bits):
        u, l, a, height = F(0), F(1), F(1), F(0)
        intervals = [(u, u+l)]
        segments = []
        for bit in bits:
            left = u+l*F(5 if bit else 2, 8)
            right = left+l/8
            newheight = height-a*l/5
            slopes = [(newheight-height)/(left-u), (height-newheight)/(u+l-right)]
            require(sorted(map(abs, slopes)) == [8*a/25, 4*a/5] and slopes[0] < 0 < slopes[1],
                    'gauge slope ranges')
            segments.extend([(u, left, height, slopes[0]), (right, u+l, newheight, slopes[1])])
            u, l, a, height = left, l/8, a/4, newheight
            intervals.append((u, u+l))
        low = height-a*l/2
        segments.extend([(u, u+l/2, height, -a), (u+l/2, u+l, low, a)])
        out = sorted(segments)
        for (x, y, h, p), (z, w, h1, p1) in zip(out, out[1:]):
            require(y == z and h+(y-x)*p == h1 and -1 <= p <= p1 <= 1,
                    'convex continuous hidden pieces')
        M = 8*32**len(bits)
        require(M*(height-low) == 4, 'leaf gap')
        for x, y, h, p in out:
            v = ((p-1)*M, -M)
            c = F(1, 4*M)
            tri = [point(-c, -c), point(1-c, -c), point(-c, 1-c)]
            require(support(tri, v) <= F(3, 4), 'one-sided gauge slopes')
        return out, intervals

    many = list(itertools.product([0, 1], repeat=7))
    family = {bits: pieces(bits) for bits in many}
    leaves = [family[x][1][-1] for x in many]
    require(all(a[1] < b[0] for a, b in zip(leaves, leaves[1:])), 'disjoint leaves')
    for j in range(8):
        ref = {}
        for bits in many:
            steps, nodes = family[bits]
            x, y = nodes[j]
            outside = tuple(row for row in steps if row[1] <= x or row[0] >= y)
            require(ref.setdefault(bits[:j], outside) == outside, 'exact univariate prefix')
    for T in range(17):
        for Q in [1, 3, 10**10]:
            k = (8*(Q+1)*(T+1)-1).bit_length()
            require(8*(T*Q+1) <= 1 << k, 'interval transcript probability')



def random_time():
    """Logarithmic midpoint integration for (A.15a), and a correlated scalar test."""
    chi = 2.0**-19
    require(3-16+81*F(1, 2**19)*2**14 < 0, 'excess time reserve')
    require(2**16/34>2600*log(2) and 4096/exp(2)<600, 'density tail constants')
    # On a log grid dt=t dx. The endpoints here are for numerical integration.
    step = 1.0/256
    rows = []
    for i in range(-9*256, 7*256):
        t = exp((i+.5)*step)
        y = 2-t/2
        mass = step*4*exp(-y*y/(2*t))/(sqrt(2*math.pi)*t**1.5)
        rows.append((mass,t,y))
    for k, target in enumerate((1.,2.,8.)):
        val = math.fsum(p*t**k for p,t,y in rows)
        require(abs(val-target) < 3e-13, 'time moments', (k,val))
    require(math.fsum(p*(t-16)**2*exp(162*chi*abs(t-16)) for p,t,y in rows)<2**14,
            'excess time moment')
    for T in (4, 16, 128):
        for delta in (-5., -1., -.25, 0., .25, 1., 5.):
            c = 2-T/2
            z = c+delta
            # Direct bridge integral in x=log(s/(T-s)).
            def bridge(i):
                q = exp((i+.5)*step)
                s = T*q/(1+q)
                var = s/(1+q)
                diff = (2-delta*q)/(1+q)
                return step*4*sqrt(var/(2*math.pi))*exp(-diff**2/(2*var))/s**2
            got = math.fsum(bridge(i) for i in range(-16*256, 72*256))
            target = 1+z/T if z>=c else (4-z)*exp(4*delta/T)/T
            require(abs(got-target)<2e-12, 'completed density', (T,z,got,target))
    for w in (0.001, -.004, .01):
        for m in (-1.,0.,.3):
            for freq in (.1,1.,3.):
                pred = exp(-.4*freq**2)*(math.cos(freq*m)-w*freq*math.sin(freq*m))
                got = math.fsum(p*math.cos(freq*(m+w*y))*exp(-.5*freq**2*(.8-w*w*t))
                                for p,t,y in rows)
                require(abs(got-pred)<3e-13, 'random time Gaussian derivative')
        for G in (.125, 1., 5.):
            # Scalar parent D=1, second displacement u=1, first displacement zero.
            V = 1/(G+1)
            K = G*V
            W = (V/(1+sqrt(1+K)))**2
            zeta = 2**-10
            diff = 0.
            for p,t,y in rows:
                child = .125+(1+math.sin(w*y))**2
                Vp = 1/(child+1/3)
                pend = (1+exp(2*chi*(t-16)*W))/2+zeta*V**2*(child-G)
                actual = exp(chi*t*W-zeta*(Vp-V))
                require(actual <= pend+1e-14 and pend>=.49, 'correlated scalar trace')
                diff += p*math.expm1(2*chi*(t-16)*W)
            require(diff < 0, 'mean excess trace')


def access_tests():
    for d in (2,3,4,11,53,10000):
        l = 1+isqrt(d)
        H = 6*l*(d+1)
        require(l*l>=d+1 and H<=4*d*d*(d+1) and
                9*d+F(9*(l*l-1),d)<=36*l*l, 'lifted chart')
        for xi in (F(1,2),F(1,2**120)):
            tau=xi/(32*H*H)
            for r in (F(1),F(H),F(H+1,2)):
                for b in (max(F(1),r/(1+H*tau)),min(H,(1+4*H*tau)*r+xi/4)):
                    require(r<=min(H,(1+H*tau)*b)<=r+xi, 'weak membership envelope')
    for m in (2,4,8,16):
        # Simultaneous kink selections of two separate midpoint probes.
        for k in range(m):
            def right(i):
                return 1 if i>=k else -1
            exact = 1-F(2*k+1,m)
            avg = F(sum(right(i) for i in range(m)),m)
            require(abs(exact-avg)<=2*F(1,m), 'reference ray')
            product = F(sum(right(i)*right(j) for i in range(m) for j in range(m)),m*m)
            require(product==avg*avg, 'independent ray product')
            for sign in (-1,1):
                change = sum(abs((sign*right(j) if i==k else right(i))-right(i))
                             for i in range(m) for j in range(m))
                require(F(change,m*m)<=F(2,m), 'batch dependent jump')



def width_and_smoothing():
    """Finite geometry, deterministic margins and one-dimensional restrictions."""
    # The radius and dimension budgets in the proof of the projection lemma.
    require(3 * (200 - 3) > 8 * 70 and 200 + 75 * 5 <= 610,
            'restricted-plane union bound')
    require(2 * (2**10)**2 > 16*4, 'excluded singular directions')
    for d in range(2, 4097):
        m = d//2
        k = (m+1)//2
        bad = (d-1)//16
        dim = d-2*bad
        require(d <= 5*k and 8*(dim-m) >= 3*d and m <= 2*(dim-m),
                'common subspace dimensions')
    # Noncommuting right singular subspaces. Both projections are exact.
    for x in itertools.product(range(-2,3),repeat=3):
        for p in [(1,0,0),(3,4,0)]:
            square = dot(x,x) - F(99,100)*F(dot(x,p)**2,dot(p,p))
            require(square >= x[2]**2, 'intersected singular subspaces')
    for b in [F(1,2**620), F(1,4), F(1,2)]:
        for t in [b/64,b*b/1000]:
            eta = b/8
            _,C,r,q,s = schedule(b,t)
            require(r*(1+C*t)>=1 and q<=r and t<=1, 'first-scale curvature budget')
            for W in [F(1),F(10),1/t,2/t]:
                rad = eta*max(t*t,t/W)/128  # divide the radius by a_N
                if t/W >= t*t:
                    require(t/32 + 4*rad*W/eta <= t/8, 'slope supremum budget')
                else:
                    require(4*rad/eta <= t*t/32, 'point stability budget')
                require(b*t/8-4*rad > b*t/64, 'exact exclusion after motion')
            for i in [0,1,2,5,13]:
                require(s**i/(r**i)**2 <= 1, 'curvature of individual scores')
            require((7*b/16 - b/16)/16 > b/64, 'regularized comparison gap')
    for d in [1,2,10,10**30]:
        require(F(1,256*d**3)<F(3,64*d**3) and F(1,4)+F(3,4*d**2)<=1,
                'scaled interior penalty')

    # Invert the stationarity equation for the mass on every score. The
    # slack coordinate is free. Use synthetic scores, including ties.
    def solve(scores, costs):
        n = len(scores)
        scale = math.log1p(n)

        def mass(z):
            return [math.expm1(scale*min(2.,max(0.,(x-z)/c)))/n
                    for x,c in zip(scores,costs)]

        lo,hi = 0., max([0.]+scores)
        if math.fsum(mass(0.))>1.:
            for _ in range(90):
                mid = (lo+hi)/2.
                if math.fsum(mass(mid)) > 1.:
                    lo = mid
                else:
                    hi = mid
        else:
            hi = 0.
        weights = mass(hi)
        require(math.fsum(weights)<=1+1e-10 and
                (not hi or abs(math.fsum(weights)-1)<1e-10),
                'simplex mass and complementary slackness')
        for i,p in enumerate(weights):
            for j,x in enumerate(scores):
                if x-scores[i] > costs[j]+1e-10:
                    require(p==0., 'excluded score has zero mass',(p,i,j,hi,scores[i],x,costs[j]))
        return weights

    rng=Random(9101)
    for n in [1,2,3,8,17,51]:
        L=[.93**i for i in range(n)]
        costs=[.03*.88**i for i in range(n)]
        for k in range(50):
            z=[0. if k==0 else .1 if k==1 else rng.uniform(-.1,.1)
               for _ in range(n)]
            h=10.**(-rng.randrange(1,8))
            zz=[a+h*b*rng.uniform(-1.,1.) for a,b in zip(z,L)]
            p, pp = solve(z,costs),solve(zz,costs)
            D=math.fsum(l*abs(a-b) for a,b,l in zip(p,pp,L))
            lhs=math.fsum(c*(a-b)**2/(a+b+1./n) for a,b,c in zip(p,pp,costs))
            require(lhs <= h*D*math.log1p(n)+1e-12 and
                    D <= 3*h*math.log1p(n)*max(l*l/c for l,c in zip(L,costs))+1e-10,
                    'shifted entropy variation')
    # Deleting an excluded suffix must not change the entropy parameter N.
    # Check a partially filled simplex with an inactive second score.
    z = [.01,-1.]
    p = solve(z,[.03,.03])
    require(p[1]==0. and abs(p[0]-math.expm1(math.log(3.)/3.)/2)<1e-12
            and abs(p[0]-solve(z[:1],[.03])[0])>1e-3,
            'prefix retains the full entropy parameter')


def simplex_curvature_budget():
    """Deterministic costs of clipping and summing the vertex increments."""
    b = F(1, 2**620)
    require(F(1,2048)-2*F(1,2**32) >= F(1,4096), 'clipped width margin')
    require((F(1,4096)-b/16-b/8-b/64)/16 >= F(1,2**17) > b/256,
            'first score versus centered lift')
    for k in range(1,161):
        n=8*k
        # Compare the signed simplex bound to the inscribed cube in B_k.
        require(math.comb(n,k)*k**k <= math.factorial(k)*64**k,
                'projected cross-polytope volume')
    for n in range(5,11):
        m=(n-1)//2
        require(n<=8*(m-m//2+1), 'first surviving section dimension')
        # The maximum displacement occurs at a vertex of the clipping box.
        for xi in itertools.product((-8,8),repeat=n):
            total=0
            for r,g in enumerate(xi,1):
                total+=g
                # Multiply the barycentric displacement by 64 n^2 at A=1/32.
                require(max(abs(n*(xi[i] if i<r else 0)-total) for i in range(n))
                        <=16*n, 'feasible clipping path')
        require(n*F(1,2)*F(1,2*n)**2 == F(1,8*n), 'vertex variance cost')


def image_rates():
    # Coordinate grouping on a simplex and the adjoint on the dual.
    for n in range(3,7):
        for k in range(2,n):
            for v in itertools.product((-1,0,1),repeat=n):
                if sum(v): continue
                rv=[sum(v[j::k]) for j in range(k)]
                require(sum(map(abs,rv))<=sum(map(abs,v)), 'image total variation')
                u=[2*j-1 for j in range(k)]
                a=[u[j%k] for j in range(n)]
                require(dot(a,v)==dot(u,rv) and max(a)-min(a)==max(u)-min(u),
                        'image slope and oscillation')
    # Leading powers in k, t_k, k times the error, and the resulting depth.
    for alpha in [F(1,10), F(1,4), F(1), F(149,100)]:
        k_power=2*alpha/3
        require(0<k_power<1 and k_power-alpha==-k_power/2==-alpha/3
                and (1-F(1,3))/2==F(1,3), 'lower-dimensional smooth rate')


def run():
    print('Finite examples and identities. Python standard library only.', flush=True)
    print('Transcript counts are deterministic. They do not estimate a probability.', flush=True)
    width_and_smoothing()
    simplex_curvature_budget()
    image_rates()
    access_tests()
    charts_and_perspectives()
    planar_quotients()
    classical_constants()
    scalar_tests()
    exact_transcripts()
    simplex_transcripts()
    require(counts['full prefix agreement'] == 1024 and
            counts['nonempty future comparisons'] == 768 and
            counts['terminal cases without a future'] == counts['last output gap'] == 256,
            'prefix coverage')
    require(counts['simplex old optimum survives'] ==
            counts['simplex annihilating score'] == 100 and
            counts['simplex future suppressed'] == 20, 'simplex coverage')
    six_dimensional_simplex()
    for key, val in linear_optimization_radii().items():
        counts['radial bracket ' + key] += val
    gauge_control()
    if verbose:
        for k, v in sorted(counts.items()):
            print('%7d  %s' % (v, k))
    print('Body, geometry and transcript checks passed.', flush=True)
    counts.clear()
    print('Euclidean appendix: exact instances and rescaled numerical diagnostics.', flush=True)
    rng = Random(20261222)
    metric_tests(rng, 480)
    true_column_tests()
    check_constants()
    rotated_tests()
    random_time()
    quadrature()
    quadrature_numeric()
    boundary_tests(rng)
    chart_tests(20261222, 8)
    if verbose:
        for key, val in sorted(counts.items()):
            print('%7d  %s' % (val, key))
    print('PASS. No finite check failed. Infinite and asymptotic arguments are analytic.')


if __name__ == '__main__':
    run()

