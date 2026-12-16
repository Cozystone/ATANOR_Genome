# ATCU mathematics

[Home](../README.md) · [Implementation](../atcu/cell.py) · [Tests](../tests/test_cell.py)

Use row states of width d. For each action learn three vectors u, v, w. For a selected action define

$$
S=u^T v-v^T u,\quad Q=(I-S)^{-1}(I+S),\quad C=I-\frac{2w^T w}{1+ww^T},\quad h'=hQC.
$$

The skew-symmetric generator has rank at most two. Its Cayley transform rotates a plane and leaves its orthogonal complement unchanged. The last factor multiplies the component parallel to w by

$$
\frac{1-\|w\|^2}{1+\|w\|^2}.
$$

This can attenuate, erase or reverse that component. Orthogonal components survive. The model receives no predefined association between a command and an operation.

## Cost and verification

With k = hS and squared area A = (u·u)(v·v) − (u·v)², the plane identity S³ = −AS gives

$$
hQ=h+\frac{2(k+kS)}{1+A}.
$$

The implementation uses dot products and vector additions. A transition takes O(d) arithmetic per example and stores 3Ad trainable scalars for A distinct actions (here A denotes the action count). E01 has 240 transition and 384 encoder/decoder parameters. This excludes optimizer state and backpropagation history. Arithmetic counts alone do not predict device latency or power. Tests compare against an explicit matrix solve and numerical gradients.

## Where it can fail

- Every fixed action changes the state only inside the span of its three vectors. Using k distinct actions leaves at least max(0,d−3k) independent components unchanged. This may protect irrelevant directions or limit representation.
- The adaptive variant replaces each direction vector by its elementwise product with 1+tanh(h). Individual state norm cannot increase in exact arithmetic. The distance between nearby states can grow because the transformation depends on h. There is no general Jacobian stability guarantee.
- Both variants map zero to zero. Neither introduces new observations during a sequence. These are transitions inside a model. A closed-loop agent needs a separate test of how it integrates fresh evidence.
- Protecting the norm of an activation says nothing about protecting learned weights. E01 uses standard backpropagation and Adam. No lifelong plasticity mechanism is claimed.
