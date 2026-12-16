# Constraints

A constraint restricts which variable vectors count as a valid solution. `ropt`
distinguishes three kinds, and they differ in *who computes them*:

| Kind | Declared | Computed by |
| --- | --- | --- |
| **Bounds** | `variables.lower_bounds` / `upper_bounds` | no separate calculation (the optimizer stays within the bounds) |
| **Linear** | `linear_constraints` | `ropt`, from the coefficients you give |
| **Nonlinear** | `nonlinear_constraints` | your evaluation function, once per realization |

Bounds and linear constraints are deterministic: they are fully described by the
configuration, so `ropt` can evaluate them itself. In contrast, your evaluation
function computes nonlinear constraints alongside the objective. They can be as
expensive as the objective and, in an ensemble, can differ between realizations.

The runnable script for this page is
[examples/constrained.py](https://github.com/TNO-ropt/ropt/blob/main/examples/constrained.py).
It adds a nonlinear constraint to the ensemble Rosenbrock problem of
[Ensemble-Based Optimization](../getting_started/ensemble.md).

!!! note

    Not every optimization method supports every kind of constraint. `ropt`
    reports an error when the configured method cannot handle what you declared;
    see [Optimizer Backends](../reference/backend.md) for what each method
    supports.

## Declaring bounds and nonlinear constraints

Both live in the configuration, next to the variables:

```python
--8<-- "examples/constrained.py:config"
```

Bounds keep every variable in $[-5, 5]$. The `nonlinear_constraints` section
declares *how many* nonlinear constraints there are and what range each value
must fall in. Here the single constraint must stay at or below $-1$. Use
`-np.inf` or `np.inf` for a one-sided constraint, and equal lower and upper
bounds for an equality.

The section declares only the bounds; the values themselves come from the
evaluation function. See
[`nonlinear_constraints`](configuration_sections.md#nonlinear_constraints) and
[`variables`](configuration_sections.md#variables) for the full field reference.
Constraint values can also be rescaled before the optimizer sees them; see
[Scaling constraints](configuration_sections.md#constraint-scales). For
nonlinear constraints, you can also choose the scales yourself from a
preliminary evaluation instead of using `auto_scale`; see
[Choose scales from a preliminary evaluation](choices.md#choose-scales-from-a-preliminary-evaluation).

## Returning a constraint from the evaluation function

An evaluation function that has constraints returns a sequence instead of a
single number: **the objectives first, then the constraints**. With one
objective and one constraint, that is a two-element list:

```python
--8<-- "examples/constrained.py:objective"
```

The order is positional, even when optional
[labels](../getting_started/quickstart.md#positions-and-labels) are configured:
it must match the order in which the objectives and constraints are configured.
See [Running Optimizations](../running/running.md#the-evaluation-function) for
the other shapes the return value can take.

Because the constraint is computed per realization and uses `A[r]`, it is
*stochastic*: each realization constrains the problem slightly differently, and
`ropt` combines them the same way it combines the objectives.

## Deciding when a constraint is satisfied

A constraint is rarely met exactly, so [`optimize`][ropt.optimize] takes a
`constraint_tolerance`. It compares violations in the scaled domain used by the
optimizer: a result counts as feasible when no scaled bound, linear, or
nonlinear constraint violation is greater than the tolerance. Constraint scales
therefore affect the meaning of this value. This check selects the result
returned by `optimize`; it does not set the optimizer's own convergence
tolerance.

```python
--8<-- "examples/constrained.py:run"
```

`result.results` is only ever the best
**feasible** evaluation; if none satisfied the constraints to within the
tolerance, the optimization returns `None` instead of a best result. A tolerance
that is too tight is a common reason for an empty result. See
[Troubleshooting](../troubleshooting/index.md).

To watch feasibility as the optimization proceeds, read `constraint_info` from
the result the result callback receives. Its `nonlinear_violation` is zero
where a constraint is met, positive by the amount it is exceeded, and `NaN` where
the constraint value is `NaN`. These are the unscaled constraint violations.
To inspect the scaled violations used by `constraint_tolerance`, read
`result.scaled.constraint_info`:

```python
--8<-- "examples/constrained.py:report"
```

## Adding a linear constraint

A linear constraint is a row of coefficients applied to the variable vector,
with bounds on the result. It never reaches your evaluation function. Equal
lower and upper bounds make it an equality. This one forces the fourth and
fifth variables to be equal:

```python
--8<-- "examples/constrained.py:linear"
```

The script adds it when run with `--linear`. One row per constraint, one
coefficient per variable; see
[`linear_constraints`](configuration_sections.md#linear_constraints) for the field
reference.

## Scaling constraints { #scaling-constraints }

Scaling changes the units used by the optimizer, not the configured feasible
region. Variable scales and offsets are substituted into linear equations
automatically. If $x=s\,y+o$, then $A x=b$ becomes
$A\,\mathrm{diag}(s)y=b-Ao$.

The `linear_constraints.scales` field then divides each equation and its bounds
by a positive per-equation scale (default: `1.0`). Set
`linear_constraints.auto_scale` (one boolean for the whole section) to estimate
an additional scale for each equation from its largest absolute coefficient
among the free variables after variable scaling. This estimate multiplies any
configured scale. See
[Scaling the equations](configuration_sections.md#linear-constraint-scales)
for the exact rule.

For nonlinear constraints, `nonlinear_constraints.scales` divides each
constraint value and its bounds by a positive scale (default: `1.0`). The
per-constraint `auto_scale` option estimates an additional scale for each
constraint from the first evaluation batch and multiplies the configured
scale. Constraints have no offsets: the optimizer works with the difference
between a constraint and its bound. See
[Scaling constraints](configuration_sections.md#constraint-scales) for the
field details. For the effects of scales on objectives, see
[Objectives](objectives.md#weights-and-scales-determine-the-trade-off-together).
