from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
import toy_model as model

def test_root_modules_import_without_editable_install():
    import toy_model, toy_methods, toy_experiment, toy_audit
    assert toy_model.ROOT.exists()

def test_no_legacy_package_or_src_reference_in_active_source():
    active=['run_toy.py','toy_model.py','toy_methods.py','toy_experiment.py','toy_audit.py','README.md','CONTRACT.md','notebooks/toy_result_check.ipynb']
    old_package='toy'+'_ppi'; old_src='src/toy'+'_ppi'
    offenders=[x for x in active if old_package in (model.ROOT/x).read_text(encoding='utf-8',errors='ignore') or old_src in (model.ROOT/x).read_text(encoding='utf-8',errors='ignore')]
    assert offenders==[]

def test_scientific_hash_excludes_execution_settings():
    cfg=model.load_config()
    before=model.canonical_json_hash(cfg.scientific_dict())
    cfg.execution.default_n_jobs=8
    assert before==model.canonical_json_hash(cfg.scientific_dict())

def test_true_spawn_parallel_matches_serial(tmp_path: Path):
    script=tmp_path/'parallel_check.py'
    script.write_text('''
from dataclasses import replace
import json, sys
sys.path.insert(0, r"'''+str(model.ROOT)+'''" )
import toy_model as m
import toy_experiment as e

def main():
 c=replace(m.load_config(), reference_size=800,n_gold=30,n_unlabeled=120,fast_repetitions=4,full_repetitions=4)
 r=m.make_reference(c.reference_size,c.base_seed); a=m.calibrate_a3(r,c.shift_a,c.mse_match_tolerance); p=m.build_frozen_proxy_map(r,c,a,float(r.z.mean()))
 s,_=e.run_repetitions(r,c,a,float(r.z.mean()),p,4,1)
 q,_=e.run_repetitions(r,c,a,float(r.z.mean()),p,4,2)
 cols=['repetition','proxy_scenario','m_repeats','method','estimate','ci_low','ci_high','ci_width','lambda_used']
 s=s[cols].sort_values(cols[:4]).reset_index(drop=True); q=q[cols].sort_values(cols[:4]).reset_index(drop=True)
 print(json.dumps({'same':s.equals(q),'rows':len(q)}))
if __name__=='__main__': main()
''')
    completed=subprocess.run([sys.executable,str(script)],capture_output=True,text=True,timeout=180)
    assert completed.returncode==0, completed.stderr
    result=json.loads(completed.stdout.strip().splitlines()[-1])
    assert result['same'] and result['rows']==128
