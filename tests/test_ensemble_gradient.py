import numpy as np
import pytest
from numpy.random import default_rng
from numpy.typing import NDArray

from ropt._core import EnsembleEvaluator
from ropt._core._gradient import (
    _apply_bounds,
    _estimate_gradients,
    _GradientData,
    _perturb_variables,
    _StochasticGradient,
)
from ropt._evaluation import (
    BatchContext,
    BatchResult,
    EvaluationFunctionContext,
    EvaluationFunctionResult,
)
from ropt._running._batch_evaluator import make_batch_evaluator
from ropt.config import GradientConfig, SamplerConfig
from ropt.context import EnOptContext
from ropt.enums import BoundaryType
from ropt.results import FunctionResults, GradientResults
from ropt.sampler.scipy import SciPySampler


def test__apply_bounds() -> None:
    variables: NDArray[np.float64] = np.array([-0.1, 0.2, 0.3, 0.4, 1.2])
    lower_bounds: NDArray[np.float64] = np.zeros(5, dtype=np.float64)
    upper_bounds: NDArray[np.float64] = np.ones(5, dtype=np.float64)

    # NONE
    response = _apply_bounds(
        variables, lower_bounds, upper_bounds, (BoundaryType.NONE,) * 5
    )
    assert variables == pytest.approx(response)

    # TRUNCATE
    expected_response_truncate: NDArray[np.float64] = np.array(
        [0.0, 0.2, 0.3, 0.4, 1.0],
    )
    response = _apply_bounds(
        variables, lower_bounds, upper_bounds, (BoundaryType.TRUNCATE,) * 5
    )
    assert expected_response_truncate == pytest.approx(response)

    # MIRROR
    expected_response_mirror: NDArray[np.float64] = np.array(
        [0.1, 0.2, 0.3, 0.4, 0.8],
    )
    response = _apply_bounds(
        variables, lower_bounds, upper_bounds, (BoundaryType.MIRROR,) * 5
    )
    assert expected_response_mirror == pytest.approx(response)

    # MIRRORING STILL FAILS BOUNDS:
    variables = np.array([-1.1, 0.2, 0.3, 0.4, 2.2])
    expected_response_mirror = np.array([0.9, 0.2, 0.3, 0.4, 0.2])
    response = _apply_bounds(
        variables, lower_bounds, upper_bounds, (BoundaryType.MIRROR,) * 5
    )
    assert expected_response_mirror == pytest.approx(response)

    # MIRRORING STILL FAILS BOUNDS:
    variables = np.array([-100, 0.2, 0.3, 0.4, 100])
    expected_response_mirror = np.array([0.0, 0.2, 0.3, 0.4, 1.0])
    response = _apply_bounds(
        variables, lower_bounds, upper_bounds, (BoundaryType.MIRROR,) * 5
    )
    assert expected_response_mirror == pytest.approx(response)


def test_gradient_estimation_skips_unweighted_and_failed_realizations() -> None:
    delta_variables = np.array(
        [
            [[1.0], [2.0]],
            [[1.0], [2.0]],
            [[1.0], [2.0]],
        ]
    )
    delta_functions = np.array([[1.0, 2.0], [np.nan, np.nan], [3.0, 6.0]])
    weights = np.array([1.0, 1.0, 0.0])

    gradients = _estimate_gradients(delta_variables, delta_functions, weights)

    np.testing.assert_allclose(gradients, [[1.0], [0.0], [0.0]])


@pytest.mark.parametrize(
    ("aggregator", "pool_realizations"),
    [("mean", False), ("stddev", False), ("mean", True)],
)
@pytest.mark.parametrize(
    ("infinite_rows", "infinite_value"),
    [
        ("all", np.inf),
        ("unperturbed", np.inf),
        ("one-perturbation", np.inf),
        ("all", -np.inf),
    ],
)
def test_gradient_estimation_preserves_infinite_evaluations(
    aggregator: str,
    infinite_rows: str,
    infinite_value: float,
    *,
    pool_realizations: bool,
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 2},
            "objectives": {"weights": [0.5, 0.5]},
            "nonlinear_constraints": {"lower_bounds": [-10.0], "upper_bounds": [10.0]},
            "realizations": {"weights": [1.0, 1.0]},
            "realization_aggregator": [{"method": aggregator}],
            "gradient": {
                "number_of_perturbations": 2,
                "pool_realizations": pool_realizations,
            },
        }
    )

    def evaluate(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> EvaluationFunctionResult:
        finite_value = float(variables.sum()) + context.realization
        infinite = context.realization == 1 and (
            infinite_rows == "all"
            or (infinite_rows == "unperturbed" and context.perturbation < 0)
            or (infinite_rows == "one-perturbation" and context.perturbation == 0)
        )
        value = infinite_value if infinite else finite_value
        return EvaluationFunctionResult(
            objectives=np.array([value, finite_value]), constraints=np.array([value])
        )

    ensemble = EnsembleEvaluator(
        context,
        make_batch_evaluator(function=evaluate, objective_count=2, constraint_count=1),
    )
    _, result = ensemble.calculate(
        np.zeros(2), compute_functions=True, compute_gradients=True
    )
    assert isinstance(result, GradientResults)
    assert result.gradients is not None
    assert result.gradients.constraints is not None
    np.testing.assert_array_equal(result.gradients.objectives[0], [np.inf, np.inf])
    np.testing.assert_array_equal(result.gradients.constraints, [[np.inf, np.inf]])
    np.testing.assert_array_equal(result.target_gradient, [np.inf, np.inf])
    assert np.all(np.isfinite(result.gradients.objectives[1]))


@pytest.mark.parametrize("pool_realizations", [False, True])
def test_gradient_estimation_excludes_infinite_zero_weight_values(
    *, pool_realizations: bool
) -> None:
    gradient = _StochasticGradient(GradientConfig(pool_realizations=pool_realizations))
    data = _GradientData(
        variables=np.zeros(2),
        functions=np.array([[1.0, 1.0], [np.inf, np.inf]]),
        perturbed_variables=np.array([[[1.0, 0.0], [0.0, 1.0]]] * 2),
        perturbed_functions=np.array(
            [[[2.0, 4.0], [3.0, 5.0]], [[np.inf, np.inf], [np.inf, np.inf]]]
        ),
    )
    estimates = gradient.estimate(data, np.array([[1.0, 0.5], [0.0, 0.5]]))
    expected = (
        [[1.0, 2.0], [np.inf, np.inf]]
        if pool_realizations
        else [[[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [np.inf, np.inf]]]
    )
    np.testing.assert_array_equal(estimates, expected)


def test_target_gradient_ignores_zero_weight_infinite_objective() -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "objectives": {"weights": [0.0, 1.0]},
        }
    )

    def evaluate(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> EvaluationFunctionResult:
        finite_value = variables[0] + context.realization
        return EvaluationFunctionResult(objectives=np.array([np.inf, finite_value]))

    ensemble = EnsembleEvaluator(
        context,
        make_batch_evaluator(function=evaluate, objective_count=2, constraint_count=0),
    )
    functions, result = ensemble.calculate(
        np.ones(1), compute_functions=True, compute_gradients=True
    )

    assert isinstance(functions, FunctionResults)
    target_objective = functions.target_objective
    assert target_objective is not None
    np.testing.assert_allclose(target_objective, 1.0)
    assert isinstance(result, GradientResults)
    assert result.gradients is not None
    target_gradient = result.target_gradient
    assert target_gradient is not None
    assert np.isposinf(result.gradients.objectives[0, 0])
    np.testing.assert_allclose(result.gradients.objectives[1], [1.0])
    np.testing.assert_allclose(target_gradient, [1.0])


def test_target_with_opposite_infinite_contributions_is_positive_infinity() -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 1},
            "objectives": {"weights": [1.0, 1.0], "maximize": [False, True]},
        }
    )

    def evaluate(
        variables: NDArray[np.float64], context: EvaluationFunctionContext
    ) -> EvaluationFunctionResult:
        assert context.realization >= 0
        assert variables.size == 1
        return EvaluationFunctionResult(objectives=np.array([np.inf, np.inf]))

    ensemble = EnsembleEvaluator(
        context,
        make_batch_evaluator(function=evaluate, objective_count=2, constraint_count=0),
    )
    functions, result = ensemble.calculate(
        np.ones(1), compute_functions=True, compute_gradients=True
    )

    assert isinstance(functions, FunctionResults)
    assert functions.target_objective is not None
    assert np.isposinf(functions.target_objective)
    assert isinstance(result, GradientResults)
    assert result.target_gradient is not None
    assert np.all(np.isposinf(result.target_gradient))


@pytest.mark.parametrize("failure", ["unperturbed", "perturbed"])
def test_gradient_estimates_distinguish_zero_weights_from_failures(
    failure: str,
) -> None:
    context = EnOptContext.model_validate(
        {
            "variables": {"variable_count": 3, "mask": [True, False, True]},
            "objectives": {"scales": [2.0], "maximize": True},
            "nonlinear_constraints": {
                "lower_bounds": [0.0],
                "upper_bounds": [10.0],
                "scales": [4.0],
            },
            "realizations": {
                "weights": [1.0, 0.0, 1.0, 1.0],
                "realization_min_success": 1,
            },
            "gradient": {"number_of_perturbations": 2},
        }
    )
    functions = np.array([[1.0, 3.0], [0.0, 0.0], [1.0, 3.0], [1.0, 3.0]])
    perturbed_functions = np.array([[[2.0, 6.0], [3.0, 7.0]]] * 4)
    perturbed_functions[1] = 0.0
    if failure == "unperturbed":
        functions[2] = np.nan
    else:
        perturbed_functions[2, 0] = np.nan
    data = _GradientData(
        variables=np.zeros(2),
        functions=functions,
        perturbed_variables=np.array([[[1.0, 0.0], [0.0, 1.0]]] * 4),
        perturbed_functions=perturbed_functions,
    )

    def evaluate(
        _variables: NDArray[np.float64], _batch: BatchContext, /
    ) -> BatchResult:
        pytest.fail("The gradient data has already been evaluated.")

    ensemble = EnsembleEvaluator(context, evaluate)
    failed_realizations = _StochasticGradient(context.gradient).failed_realizations(
        data
    )
    calculation = ensemble._compute_gradients(  # ruff: ignore[private-member-access]
        data,
        context.variables.mask,
        objective_weights=np.array([[1.0], [0.0], [1.0], [0.0]]),
        constraint_weights=np.array([[1.0], [0.0], [1.0], [1.0]]),
        failed_realizations=failed_realizations,
    )
    expected_objectives = np.array(
        [[1.0, 0.0, 2.0], [0.0, 0.0, 0.0], [np.nan, np.nan, np.nan], [0.0, 0.0, 0.0]]
    )
    expected_constraints = np.array(
        [[3.0, 0.0, 4.0], [0.0, 0.0, 0.0], [np.nan, np.nan, np.nan], [3.0, 0.0, 4.0]]
    )
    for estimates, objective_scale, constraint_scale in (
        (calculation.estimates, 1.0, 1.0),
        (calculation.scaled_estimates, -0.5, 0.25),
    ):
        assert estimates is not None
        assert estimates.constraints is not None
        np.testing.assert_array_equal(
            estimates.objectives[:, 0], objective_scale * expected_objectives
        )
        np.testing.assert_array_equal(
            estimates.constraints[:, 0], constraint_scale * expected_constraints
        )
    assert calculation.scaled_aggregates is not None
    assert calculation.scaled_aggregates.constraints is not None
    np.testing.assert_array_equal(
        calculation.scaled_aggregates.objectives, [[-0.5, 0.0, -1.0]]
    )
    np.testing.assert_array_equal(
        calculation.scaled_aggregates.constraints, [[0.75, 0.0, 1.0]]
    )


def test_variable_perturbation_enopt() -> None:
    expected_perturbations = [
        [
            [
                0.013143932482607458,
                0.044310667426605846,
                0.1271962630644624,
                0.07259872095663066,
                0.10901154498199285,
                0.09195518956286257,
                0.03137681768145098,
                0.09039761102051466,
                0.045870227441709197,
                0.04568054419205199,
                0.06675836593352286,
                0.014296520325947581,
                0.12170830520508293,
                0.028645516241294522,
                0.11231347098297302,
                0.06921605619265588,
            ],
            [
                0.13920165398143983,
                0.029701529310408967,
                0.047210257176504115,
                0.07978845632794129,
                0.04737355490999022,
                0.10449607207793685,
                0.1402815197345309,
                0.11964033966325141,
                0.09943848221561255,
                0.054501105344238805,
                0.12599511135298563,
                0.11570153109859718,
                0.08173104222886356,
                0.06245571564144914,
                0.044211656391953846,
                0.0008883902254777504,
            ],
            [
                0.12391146464105754,
                0.045902194334259086,
                0.044292632707384226,
                0.0711190034837334,
                0.10599405923063684,
                0.15118306182559055,
                0.11286618879759056,
                0.04872392869507806,
                0.09810637789445714,
                0.0012800158459848124,
                0.13339692633443534,
                0.05417623375852973,
                0.028412042500647126,
                0.030246994978389737,
                0.05923193361898135,
                0.042760753871502834,
            ],
            [
                0.17709549736572894,
                0.02679094260597021,
                0.06443038715784852,
                0.06430249477928195,
                0.06441360613698689,
                0.06586729309763545,
                0.039121857090502546,
                0.034129624976794046,
                0.018591974896435784,
                0.01260873066257951,
                0.0727153416554606,
                0.11121881753479382,
                0.034945792949368594,
                0.03426924804781077,
                0.046475858533867626,
                0.03936801293805477,
            ],
            [
                0.009213487451247213,
                0.13095540160184596,
                0.08474999437787333,
                0.027315248640098377,
                0.07785858807699257,
                0.0411771363692134,
                0.052618128331266,
                0.08149819157895571,
                0.10934822459872673,
                0.1377762064620639,
                0.1470954724474519,
                0.049557064628452864,
                0.03711257044332452,
                0.06717987509610089,
                0.06871716061441564,
                0.02568890537775701,
            ],
            [
                0.03157623558826185,
                0.10336368602104241,
                0.14489005068703803,
                0.051574957581041386,
                0.030601739450233034,
                0.04893143966879051,
                0.0134434320014978,
                0.04965641151053459,
                0.08282220707338772,
                0.05773285192053224,
                0.1236288798530803,
                0.0695444016110217,
                0.0861559763667112,
                0.05476212337952535,
                0.12808328532801777,
                0.0012827198896714215,
            ],
            [
                0.04742043298498853,
                0.004015566215990432,
                0.1041136753505844,
                0.10541611448115122,
                0.037211620349336644,
                0.14600566591517442,
                0.048336870218037294,
                0.00586885599741864,
                0.04763977475819112,
                0.07980102549705377,
                0.05018039925364652,
                0.17527602999336045,
                0.10486933253899702,
                0.14876397193614144,
                0.13159427215454714,
                0.021889233918437848,
            ],
            [
                0.043712069666742515,
                0.07372428434364228,
                0.030480163204652022,
                0.11865521278918569,
                0.020839445203028613,
                0.031265578101691074,
                0.07950670837631815,
                0.10266582505951691,
                0.04388433079339729,
                0.04900939122799271,
                0.10234908512513213,
                0.07470293424320865,
                0.04783566144430481,
                0.07792517461274441,
                0.06610607540751777,
                0.07513164617494864,
            ],
            [
                0.16266155909013308,
                0.04743960381623062,
                0.03581185710267708,
                0.133581539705488,
                0.0277149677960705,
                0.14909447378386242,
                0.0534901096894021,
                0.06699197590221344,
                0.09838141405704356,
                0.12245548477065502,
                0.1117499325833947,
                0.05181823223721199,
                0.04377855822510775,
                0.07957363230274925,
                0.06903595361156795,
                0.030286344638481726,
            ],
            [
                0.08313640374202519,
                0.11240598100807374,
                0.07112533524869327,
                0.14109998585254874,
                0.08351510646372082,
                0.05530934995968665,
                0.06821074449657094,
                0.035294506641587085,
                0.010135101593650324,
                0.08562642556665054,
                0.01923748412195367,
                0.04408540138350989,
                0.057639997314752556,
                0.0814552087091204,
                0.0853580993305465,
                0.06511117714138812,
            ],
        ],
    ]
    variables = [
        0.0626,
        0.0627,
        0.0628,
        0.0629,
        0.0630,
        0.0631,
        0.0632,
        0.0633,
        0.0617,
        0.0618,
        0.0619,
        0.0620,
        0.0621,
        0.0622,
        0.0623,
        0.0624,
    ]

    config_dict = {
        "variables": {
            "variable_count": len(variables),
            "lower_bounds": 0.0,
            "perturbation_magnitudes": 0.05,
        },
        "objectives": {"weights": [1.0]},
        "gradient": {"number_of_perturbations": 10},
    }

    context = EnOptContext.model_validate(config_dict)
    sampler = SciPySampler(SamplerConfig())
    sampler.init(
        variable_count=context.variables.variable_count,
        mask=None,
        rng=default_rng(123),
    )
    perturbations = _perturb_variables(context, np.array(variables), (sampler,))
    assert expected_perturbations == pytest.approx(perturbations)
