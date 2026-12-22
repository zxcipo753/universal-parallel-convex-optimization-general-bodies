# Parallel Convex Minimization on Every Known Convex Body

**Qian Peng** (corresponding author, [email](mailto:qianpeng@student.unimelb.edu.au), [ORCID](https://orcid.org/0009-0009-2486-2485)) and **Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669))  
December 22, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

## Result

Fix a known compact convex set $K$ of affine dimension $d\ge1$. A convex objective on $K$ is 1-Lipschitz in the norm with unit ball $D=K-K$. The diameter of $K$ in this norm is one. This is half the usual norm on a symmetric unit ball and total variation on the probability simplex.

At accuracy $\varepsilon=d^{-\alpha}$, for each fixed $\alpha\ge1/4$, the randomized number of adaptive rounds is $d^{1/2+o(1)}$ uniformly in $K$. A single sufficiently large fixed polynomial width suffices for the upper bound. The lower bound applies on **every individual body** at every fixed polynomial width. Fix the width degree before increasing the dimension.

| Accuracy | Rounds required on each body |
| --- | --- |
| $0<\alpha<1/4$ | $\Omega(d^{2\alpha})$ |
| $\alpha=1/4$ | $\Omega(\sqrt{d/\log d}\,\log\log d)$ |
| $\alpha>1/4$ | $\Omega(\sqrt{d\log d})$ |

The upper bound is $O(\sqrt d\,L^{11/4}J^{-1/4})$ with $L=\log(2d/\varepsilon)$ and $J=\log(2+L)$ for $0<\varepsilon<1$. The precise lower bound at inverse-polynomial accuracies is in Theorem 1. The logarithmic gap remains open. At the transition the Euclidean ball admits $O(\sqrt d/(\log d)^{1/3})$ rounds. Below the transition the optimal exponent can depend on the body.

## What is counted

A round is a batch of simultaneous **objective queries**. The algorithm can use feasible values alone or relative interior supporting subgradients alone. The function is fixed before the private seed. Subgradients may be selected jointly using the entire current batch and past replies. The output is feasible on every branch. The upper algorithm gives probability at least 0.99 of meeting the tolerance and expected gap at most the tolerance. The lower bound applies even if only one of success probability 2/3 or the expectation bound is required, and permits arbitrary query centers with exact neighborhood replies.

Geometry is free for the query theorem. Polynomial sequential real arithmetic additionally uses affine coordinates and either of the following access models.

* A supplied rounding chart and inverse as in Theorem 1, together with exact membership, exact gauge comparisons, or exact separation that decides membership. A John position is sufficient.
* Exact linear optimization returning attaining points. Sections 2.1 and 2.3 give the rounding and radial certificates.

These geometric requests, operations and boundary comparisons have unit cost in that arithmetic model. The lower-bound position is existential. No computation of an $M$-ellipsoid is needed. The result leaves open parallel arithmetic depth and bit costs for arbitrary body descriptions. An unspecified weak membership answer cannot certify that a boundary query is feasible.

## Reading the proof

* Section 2 implements the value measurements of the Euclidean procedure from either original interface. Appendix A gives the frame proof and its error bounds.
* Sections 3 and 4 separate feasible images from slope constraints. A single quotient preserves mean support after every earlier column is annihilated. Comparing scores at one common argument controls even probes of unbounded norm. Appendix B proves the symmetric position and covering estimates used for the explicit constants.
* Sections 5 and 6 derive the exponent, treat the boundary on the ball and give a counterexample for a one-sided gauge at an arbitrary prescribed origin.

The Euclidean algorithm and ball boundary analysis come from [Parallel Convex Minimization at and across the Accuracy Threshold](https://doi.org/10.5281/zenodo.25423143). [Parallel Convex Minimization on ℓₚ Balls](https://doi.org/10.5281/zenodo.25512696) obtains the fixed-$p$ and simplex exponents and gives a multilevel lower bound in Section 7. The present bound is uniform even for $p=p(d)$ and includes the cube in the boundary estimate with the extra $\log\log d$ factor, beyond the finite-$p$ line of that paper's equation (29).

## Reproduction

Run these commands from this directory. The manuscript uses one LaTeX source and an inline bibliography. The verifier needs Python 3.8 or later and only the standard library.

~~~sh
tectonic -X compile main.tex
OMP_NUM_THREADS=1 python3 -W error verify.py
python3 -O verify.py
~~~

An unsuccessful check raises an exception even under optimization. The final line on success starts with **PASS**. No network access, external data, or third-party Python packages are used by the verifier.

The exact checks include determinant exchanges, radial brackets, quotient identities, optimality certificates, scalar discounts, matrix calculations and moment identities. Floating-point checks include quadrature and small Gaussian runs. The latter use the known toy optimum to select a bin, numerical stencils and refinements. Some trajectories may vary across interpreters.

| Deterministic transcript examples | What is counted |
| --- | --- |
| Eight dimensions | 1,024 indexed agreements, of which 768 have a nonempty future and 256 check the terminal gap |
| Four-simplex | 208 optimality certificates, 100 old and 100 current scores, 20 future comparisons |
| Six-simplex | 864 optimality certificates including 72 nonzero slab multipliers, 216 prefix agreements and 216 pairwise future comparisons |

The radial bracket tests check 591 outputs against exact facets, with early stopping and improvements from previously seen vertices. The script includes rescaled examples and repeated centers. The counts supply no empirical estimate for Theorem 4. Concentration, existence of simultaneous covers, all-strategy statements and asymptotic bounds are proved analytically. The full algorithm at the theoretical polynomial sample sizes is not run.
