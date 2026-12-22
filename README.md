# Parallel Convex Minimization on Every Known Convex Body

Qian Peng (corresponding author, [email](mailto:qianpeng@student.unimelb.edu.au)) and Peiwei Wu  
December 22, 2026

[Paper](main.pdf) · [Source](main.tex) · [Finite checks](verify.py) · [Lean companion](lean/README.md)

## Result and scope

Let $K$ be a known compact convex set of affine dimension $d$ and measure displacements in the norm with unit ball $D=K-K$. On **each** such body, randomized convex minimization of a 1-Lipschitz objective at error $d^{-\alpha}$ takes $d^{1/2+o(1)}$ objective-query rounds for every fixed $\alpha\ge 1/4$, with sufficiently large polynomial batches. If the gradient must also be 1-Lipschitz from the displacement norm to its dual, we prove the same exponent for fixed $\alpha\ge 3/2$. The latter is a sufficient range.

The algorithm uses $O(\sqrt d\,\log^{5/2}(2d/\varepsilon))$ rounds with feasible values alone or relative interior subgradients alone. Supports may be chosen jointly after seeing the batch and history. The objective is fixed before the private seed. The output is feasible on every branch. The same algorithm guarantees expected gap at most the tolerance and success probability at least 0.99.

| Error $d^{-\alpha}$ | Lower bound at any fixed polynomial width | Additional unit gradient Lipschitz bound |
| --- | --- | --- |
| $0<\alpha<1/4$ | $\Omega(d^{2\alpha})$ | $\Omega((d^\alpha/\log(2d))^{1/3})$ |
| $\alpha=1/4$ | $\Omega(\sqrt{d/\log d}\,\log\log d)$ | $\Omega((d^\alpha/\log(2d))^{1/3})$ |
| $1/4<\alpha<3/2$ | $\Omega(\sqrt{d\log d})$ | $\Omega((d^\alpha/\log(2d))^{1/3})$ |
| $\alpha=3/2$ | $\Omega(\sqrt{d\log d})$ | $\Omega(\sqrt{d/\log d}\,\log\log d)$ |
| $\alpha>3/2$ | $\Omega(\sqrt{d\log d})$ | $\Omega(\sqrt{d\log d})$ |

Either an expected-gap criterion or a success requirement of 2/3 suffices for the lower bounds. In the middle column and for $\alpha\ge3/2$ in the last column the hard functions can be smooth and strictly convex with an interior global minimizer. For smaller $\alpha$ the last column uses a lower-dimensional image. Its pullback need not be strictly convex. Theorem 1 allows even exact neighborhood replies of radius $c\varepsilon/\sqrt{d\log(2d)}$ at arbitrary centers. Theorem 4 gives the finite construction. Section 4.5 adds the interior guarantee. Lemma 4A uses a separate regularized maximum for the upper curvature estimate (14a). On a simplex the first-scale curvature cost $\Theta(d/A)$ is necessary for this particular family even on the feasible set. Section 5.1 explains the scaling in the last column.

## Proof guide

* Section 2 gives the affine chart, certified inward endpoints and the reduction to a Euclidean value algorithm. One random interior subgradient per endpoint occurrence suffices. The oracle-round model allows arbitrary local computation. The additional polynomial sequential work bound assumes an attaining linear optimizer or a supplied chart with calibrated membership access. The exponents in the implementation are large. The result makes no parallel arithmetic depth or general input bit-complexity claim.
* Section 3 and Appendix B construct one quotient with simultaneous volume, width and radius bounds. Section 4 compares scores after every adaptive prefix and controls all slopes over the neighborhood at once. Section 6 shows how the choice of normalization matters.
* Appendix A builds on [Parallel Convex Minimization at and across the Accuracy Threshold](https://doi.org/10.5281/zenodo.25509493) and [Parallel Convex Minimization on ℓₚ Balls](https://doi.org/10.5281/zenodo.25512697). Sections A.5.2–A.6 and A.7.4 give the random time, the trace estimate for the correlated covariance change and the finite sampler.

## Reproduction

The TeX source contains the bibliography and vector illustration. The Python program uses only the standard library, with Python 3.8 or later.

~~~sh
tectonic -X compile main.tex
python3 -W error verify.py
python3 -O -W error verify.py --details
~~~

The program uses explicit checks that remain active under Python optimization. Exact calculations include geometric certificates, conditional score comparisons, spectral dimension budgets, margins for the neighborhoods and the interior penalty, and the simplex perturbation budget. Finite transcripts stop before convolution. The shifted-entropy checks solve small scalar multiplier problems numerically. Additional numerical tests integrate the random-time law, check the two branches of its completed density and evaluate a scalar trace with correlated curvature. The illustrative Gaussian trajectories use a known optimum to pick a bin and retain the fixed-time rule. They do not run the algorithm at its theoretical sample sizes or establish the probability guarantees.
