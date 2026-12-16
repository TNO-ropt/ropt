# Realization Filters

A realization filter selects, for each evaluation batch, which realizations
contribute to the combined function or gradient value. Filters enable
risk-aware optimization (for example, focusing on the worst-performing
realizations) and common variance-reduction techniques.

`ropt` ships a **CVaR filter** in the `ropt.realization_filter.default`
module, which selects the realizations contributing to the
Conditional-Value-at-Risk tail. It can be configured for objectives, for
constraints, or both.

## Selecting a filter

Filters are listed at the top level of the configuration and referenced from the
objectives or nonlinear constraints that use them, so different objectives can be
filtered differently. This one optimizes the conditional expectation of the worst
40% of 10 realizations:

```python
CONFIG = {
    "variables": {"variable_count": 5, "perturbation_magnitudes": 1e-6},
    "realizations": {"weights": [1.0] * 10, "realization_min_success": 4},
    "objectives": {
        "weights": [1.0],
        "realization_filters": [0],   # objective uses filter 0
    },
    "realization_filter": [
        {
            "method": "default/cvar-objective",
            "options": {"sort": [0], "percentile": 0.4},
        },
    ],
    "gradient": {"number_of_perturbations": 5},
}
```

Omit both fields to leave every realization at its configured weight. At each
evaluation a filter returns per-realization weights that replace
`realizations.weights` for that evaluation. A function whose filter entry is
`None` keeps its configured realization weights, even when other functions use
filters. See [Sharing optimizer components by
index](configuration.md#sharing-optimizer-components-by-index) for the indexing
pattern, and [`realization_filter`](configuration_sections.md#realization-filter)
for the fields of a filter configuration.

For each function evaluation, `realization_min_success` applies to the
realizations with non-zero weights for that function after filtering. If every
realization with a non-zero configured weight fails, the filter is skipped.

See [`CVaRObjectiveOptions`][ropt.realization_filter.default.CVaRObjectiveOptions]
for the parameters. The corresponding constraint variant is
[`CVaRConstraintOptions`][ropt.realization_filter.default.CVaRConstraintOptions].

## Interaction with `evaluation_policy`

With `optimizer.evaluation_policy = "separate"`, the filter weights are known
before the gradient evaluation. Realizations with zero weight for every
objective and constraint are skipped and do not count as successes. In a
[combined batch](gradients.md#evaluation-policy), the perturbations are
evaluated for all realizations with non-zero configured weights.

In the example above, if all 10 realizations succeed in the function
evaluation, the filter selects four. The default minimum of 10 would make both
the function and gradient evaluations fail because each requires ten
successful contributors. Setting
[`realization_min_success`](configuration_sections.md#realizations) to `4`
requires at least four successes for each filtered function and gradient.

## Writing a custom filter

Custom filters are plugins implementing the
[`RealizationFilter`][ropt.realization_filter.RealizationFilter] base class,
whose abstract methods define what a filter must provide. If an entry point
cannot reach your filter (for example, in a script or notebook), add it with
[`register_plugin`][ropt.plugins.register_plugin]. It is then
selected by its `"plugin/method"` string exactly like an installed one. An
instance can also be passed directly in the `realization_filter` section of
the configuration, which needs no registration.

The filter receives the configured realization weights as the keyword argument
`configured_weights`, normalized to sum to one and separate from the
per-objective `objective_weights`.
A filter can use these values as its starting weights, for example with
`weights = configured_weights.copy()`, then set excluded entries to zero or
reweight the others. The returned weights replace the configured weights; they
are not multiplied by them automatically.

Realizations with zero configured weight are not evaluated; their rows contain
`0.0`, not failed values. A filter must return zero weight for these rows and
exclude them from ranking. Failed evaluations contain `NaN` and should also
receive zero weight. If no realization can receive positive weight, the filter raises
[`TooFewRealizations`][ropt.exceptions.TooFewRealizations].

The runnable script is
[examples/realization_filter.py](https://github.com/TNO-ropt/ropt/blob/main/examples/realization_filter.py),
which implements a filter that puts all weight on the median realization,
registers it, and selects it from the configuration as `"custom/median"`.

## How CVaR filters work

The `cvar-objective` method:

1. Computes a weighted sum of the objective values specified by the `sort`
   indices for each realization (using the objective weights from the
   configuration). If a single objective index is given, no weighting is
   applied. The objective [scales](configuration_sections.md#objective-scales) are
   applied first, and objectives marked in
   [`maximize`](configuration_sections.md#objective-direction) have their sign flipped,
   per objective, so that the sum ranks realizations the way the optimizer
   would.
2. Conceptually sorts realizations by that value, worst first. Since step 1
   flipped the sign of any maximized objective, the worst outcomes are the
   highest values.
3. Takes the `percentile` fraction of realizations from the start of that
   order.
4. Gives each selected realization the same weight, one divided by the number
   of valid realizations. If `percentile` does not cover a whole number of
   realizations, the realization at the boundary receives the leftover
   fraction instead. All other realizations receive zero.
5. Failed realizations (NaN values) and realizations with zero configured weight
   are excluded from both the ranking and the count of valid realizations.

With 10 valid realizations, `percentile = 0.3` gives exactly three realizations
a weight of `0.1` each. At `percentile = 0.35`, the fourth receives `0.05`.

The magnitudes of positive configured realization weights are not used by either
CVaR variant.

The `cvar-constraint` variant applies the same steps to a single constraint
function, named by `sort`, ranking realizations by their violation of that
constraint, largest first. The violation is the distance to the violated side,
`maximum(lower - c, c - upper)`, where `c` is the constraint value and `lower`
and `upper` are the bounds it was configured with. It is positive when the
constraint is violated and negative by the amount of slack otherwise, and one
expression covers the three kinds of constraint:

- Bounded from above: the largest values are the most violated.
- Bounded from below: the smallest values are the most violated.
- An equality: the values furthest from the bound, in either direction.

!!! note
    Realizations reach a filter with their objectives and constraints exactly
    as the evaluator returned them: neither scaled nor flipped for direction,
    since both belong to the aggregate and these are per-realization values. A
    filter that ranks by what the optimizer minimizes applies them itself, as
    the CVaR filter does. A constraint has no direction to apply, and the
    constraint bounds reach the filter in the same unscaled domain as the
    values, so the two can be subtracted directly. A constraint scale, being
    positive, leaves the order within one constraint unchanged.

!!! note "Weight normalization"
    The optimizer normalizes all filter-produced weights to sum to one before
    use, so any non-negative values are permissible.
