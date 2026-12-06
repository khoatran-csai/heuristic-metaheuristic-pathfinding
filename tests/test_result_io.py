import json
import math

from src.core.types import PlanResult
from src.utils.result_io import save_plan_result


def test_export_keeps_failure_and_uses_standard_json_null(tmp_path):
    result = PlanResult('SPSO-3D', False, convergence_history=[math.inf, 12.],
                        metadata={'candidate_cost': math.nan})
    target = tmp_path / 'run.json'
    save_plan_result(result, target, terrain_seed=42)
    data = json.loads(target.read_text(), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    assert not data['result']['success']
    assert data['result']['cost'] is None
    assert data['result']['convergence_history'] == [None, 12.]
    assert data['result']['metadata']['candidate_cost'] is None
    assert data['terrain_seed'] == 42
