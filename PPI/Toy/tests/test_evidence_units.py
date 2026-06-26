from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import pandas as pd
import toy_model as model
import toy_experiment as experiment
import toy_audit as audit

def test_actual_reference_hash_detects_mutation(tmp_path: Path):
    cfg=replace(model.load_config(),reference_size=300)
    paths=model.ensure_output_tree(tmp_path,'fast')
    ref,info=model.load_or_create_reference(cfg,paths.generated)
    a3=model.calibrate_a3(ref,cfg.shift_a,cfg.mse_match_tolerance)
    manifest=model.write_reference_manifest(paths.generated,info,ref,float(ref.z.mean()),a3)
    (paths.audit/'reference_manifest.json').write_text(json.dumps(manifest))
    run={'reference_sha256':manifest['reference_sha256'],'reference_identity':manifest['reference_identity']}
    assert audit.validate_reference_sha256(paths,run)
    table=pd.read_parquet(paths.generated/'toy_reference.parquet')
    table.loc[0,'z']=0.123456
    table.to_parquet(paths.generated/'toy_reference.parquet',index=False)
    assert not audit.validate_reference_sha256(paths,run)

def test_missing_p4_contract_is_false(tmp_path: Path):
    paths=model.ensure_output_tree(tmp_path,'fast')
    assert audit.load_p4_frozen_proxy_contract(paths)['pass'] is False

def test_required_final_contract_adds_render_and_checks(tmp_path: Path):
    paths=model.get_mode_paths(tmp_path,'fast')
    required=model.required_mode_files(paths,final=True)
    assert {'self_check','code_check','rendered_notebook','rendered_html'}.issubset(required)

def test_code_check_is_output_independent(tmp_path: Path):
    # only verify source-only preflight on the real project root; no outputs are read
    result=audit.run_code_check('fast',model.ROOT)
    assert result['passed']
