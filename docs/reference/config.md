# Configuration Classes

::: ropt.context.EnOptContext
    options:
        members:
            - get_objective_scales
            - get_constraint_scales
            - get_objective_offsets
            - get_nonlinear_constraint_bounds
        show_bases: false

::: ropt.config
    options:
        members:
            - VariablesConfig
            - ObjectiveFunctionsConfig
            - LinearConstraintsConfig
            - NonlinearConstraintsConfig
            - RealizationsConfig
            - OptimizerConfig
            - BackendConfig
            - GradientConfig
            - RealizationAggregatorConfig
            - RealizationFilterConfig
            - SamplerConfig
        group_by_category: false
        show_bases: false

::: ropt.config.constants

::: ropt.config.options
