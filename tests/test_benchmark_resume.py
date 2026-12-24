"""Saved 2D results must be resumable on a machine other than the one that made them."""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

import experiment_common as common


def test_archived_scenarios_match_after_removing_machine_paths(tmp_path):
    with zipfile.ZipFile(ROOT/'output/run_data.zip') as bundle:
        previous = json.loads(bundle.read('scenario_split.json'))
        hashes = json.loads(bundle.read('benchmark_manifest.json'))['input_hashes']
    chosen = common.discover(common.load_config(ROOT/'configs/exp_config.yaml'), tmp_path)
    assert common.portable(previous) == common.portable(chosen)
    assert hashes == {item['instance_id']: item['grid_sha256'] for item in chosen}


def test_a_different_scenario_is_still_rejected():
    item = dict(instance_id='a', source_map='data\\room\\x.map', start=[1, 1], grid_file='C:\\x.npy', grid_sha256='1')
    other = dict(item, source_map='data/room/x.map', grid_file='/tmp/x.npy')
    assert common.portable([item]) == common.portable([other])
    assert common.portable([item]) != common.portable([dict(other, start=[1, 2])])


def test_benchmark_is_repeated_with_the_saved_parameters(tmp_path):
    from scripts.reproduce_all import pin_parameters
    (tmp_path/'chosen_parameters.json').write_text('{"parameters": {"alpha": 2, "beta": 4, "rho": 0.05}}')
    (tmp_path/'ablation_results.csv').write_text(
        'algorithm,alpha,beta,rho,success,cost\nACO,1,4,0.3,True,4\nACO,2,4,0.05,True,4\nACO,1,1,0.3,False,\n')
    with zipfile.ZipFile(tmp_path/'run_data.zip', 'w') as bundle:  # as compact_output leaves it
        for name in ('chosen_parameters.json', 'ablation_results.csv'):
            bundle.write(tmp_path/name, name)
            (tmp_path/name).unlink()
    report = pin_parameters(tmp_path, ROOT/'output/run_data.zip')
    assert report['saved'] == {'alpha': 1.0, 'beta': 4.0, 'rho': 0.3}
    assert json.loads((tmp_path/'chosen_parameters.json').read_text())['parameters'] == report['saved']
    assert (report['tied_best'], report['settings']) == (2, 3)
