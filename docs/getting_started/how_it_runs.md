# How an Optimization Runs

This page describes what happens during a call to [`optimize`][ropt.optimize].
The optimization algorithm chooses **points** to evaluate. Each point is a
vector of variable values. `ropt` calls your evaluation function for each point
and each **realization** (one member of the ensemble), and combines the values
across realizations. The algorithm uses the combined values to choose the next
point or to stop.

For example, suppose the target value for a variable is 0 in one realization
and 2 in another. Both are equally likely. Starting at 0, we minimize the
mean squared distance to the two targets:

```python
from ropt import optimize

config = {
    "variables": {"variable_count": 1},
    "realizations": {"weights": [0.5, 0.5]},
}

def objective(variables, context):
    target = (0, 2)[context.realization]
    return (variables[0] - target) ** 2

outcome = optimize(config, [0.0], objective)
if outcome.results is not None:
    print("Best point:", outcome.results.variables)
    print("Mean squared distance:", outcome.results.target_objective)
```

At the starting point, `objective` returns 0 for the first realization and
4 for the second, giving a mean of 2. The optimization finds a point close
to 1, halfway between the targets. There the squared distances are both
close to 1, so their mean is also close to 1.

## The steps of an optimization

The diagram follows a call to [`optimize`][ropt.optimize]. Solid blue arrows
show inputs and requests, dashed teal arrows show returned values, and the
dotted purple arrow shows evaluation events.

```mermaid
flowchart TB
    setup["Your program"]
    setup -->|Starting point| opt["optimize"]
    opt --> backend["Optimization algorithm<br/>(backend plugin)"]
    backend -->|Trial points| ensemble["Ensemble evaluation:<br/>combines realizations,<br/>estimates gradients"]
    ensemble -->|Values and gradients| backend
    ensemble -->|Batch| batch["Calls to your function:<br/>one at a time,<br/>or on a pool"]
    batch -->|Point and realization| model["Your evaluation<br/>function"]
    model -->|Objectives and constraints| batch
    batch -->|Values per realization| ensemble
    ensemble -.->|Evaluation events| handlers["Event handlers"]
    handlers --> results["Best evaluation<br/>for your program"]
    %% Keep request, response and event styles aligned with the edge order above.
    linkStyle 0,1,2,4,5 stroke:#2457a4,stroke-width:2px
    linkStyle 3,6,7,9 stroke:#007b70,stroke-width:2px,stroke-dasharray:6 4
    linkStyle 8 stroke:#7552a4,stroke-width:2px,stroke-dasharray:2 4
```

At the start of each call, `ropt` validates the
[configuration](../optimizer_setup/configuration.md) and creates the
components that the configuration selects. The
[plugin system](../advanced/plugin_discovery.md) provides four types of
component: optimizer backends, samplers, realization filters and realization
aggregators.

## The optimization loop

[`optimize`][ropt.optimize] starts the configured
[backend](../optimizer_setup/optimizer.md), which runs the optimization
algorithm. The default backend uses SciPy. For its trial points, the algorithm
requests function values, gradients or both from `ropt`. `ropt` evaluates the
ensemble, as described in the next sections, and returns the combined values.
The algorithm uses them to choose further points or to stop.

For [evaluation without optimization](../running/running.md#evaluating-without-optimizing),
you supply one point to [`evaluate`][ropt.evaluate] or several to
[`evaluate_batch`][ropt.evaluate_batch]. Both skip the optimization loop, but
evaluate the ensemble in the same way. Instead of only the best point, the
returned [`EvaluationResult`][ropt.EvaluationResult] contains one result per
input point, in order.

## From a point to function calls

`ropt` collects the calls to your function that a request needs into a
**batch**. Each call evaluates one point for one realization. In the example,
computing the mean at a trial point requires two calls to `objective`, one for
each realization. If the algorithm requests a gradient, a
[sampler](../optimizer_setup/samplers.md) generates perturbations of the
variables. The batch then also contains calls at the perturbed points, which
`ropt` uses to [estimate the gradient](../optimizer_setup/gradients.md).

The [`EvaluationFunctionContext`][ropt.EvaluationFunctionContext] passed as
`context` identifies the call, including its realization and any
perturbation. Your function returns the objective values, followed by any
nonlinear constraint values, for that realization.

By default, `ropt` makes these calls one at a time, in your program. A
[session](../running/sessions.md) can supply a pool that
[runs the calls in parallel](../running/parallel.md) on threads, in separate
processes or as jobs on an HPC cluster. Only the calls to your function go to
the pool. The rest of the optimization, including the event handlers, stays in
your program.

## From function values to results

`ropt` collects the values that your function returns. For each point, it
applies any configured
[realization filters](../optimizer_setup/realization_filters.md) to adjust
the weights. A [realization aggregator](../optimizer_setup/realization_aggregators.md)
then combines the values across realizations for each objective and nonlinear
constraint. The default is the weighted mean used in the example. For multiple
objectives, the weighted sum of the scaled objectives gives the **target
objective**.

At the end of each batch, `ropt` sends the results to
[event handlers](../results/handlers.md). A built-in handler keeps the
valid evaluation with the lowest target objective. This need not be the
last point the algorithm tried.

[`optimize`][ropt.optimize] returns the best result it found, along with
information about how the run ended.

You can also collect results as the run proceeds or evaluate in parallel. See
[Getting Output](../results/output.md) and
[Running in Parallel](execution.md).
