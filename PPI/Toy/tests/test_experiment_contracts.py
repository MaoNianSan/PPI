from __future__ import annotations
from dataclasses import replace
import pandas as pd
import toy_model as model
import toy_experiment as experiment

def small_state():
    c=replace(model.load_config(),reference_size=900,n_gold=30,n_unlabeled=120,fast_repetitions=4,full_repetitions=4)
    ref=model.make_reference(c.reference_size,c.base_seed)
    a3=model.calibrate_a3(ref,c.shift_a,c.mse_match_tolerance)
    p=model.build_frozen_proxy_map(ref,c,a3,float(ref.z.mean()))
    return c,ref,a3,p

def test_one_repetition_shares_split_and_measurement_per_m():
    c,ref,a3,p=small_state()
    _,contracts=experiment.run_single_repetition(0,ref,c,a3,float(ref.z.mean()),c.n_gold,c.n_unlabeled,p)
    d=pd.DataFrame(contracts)
    for _,g in d.groupby('m_repeats'):
        assert g.proxy_scenario.nunique()==len(c.proxy_scenarios)
        assert g.split_hash.nunique()==1
        assert g.measurement_hash.nunique()==1
        assert g.paired_measurement_path.eq(True).all()

def test_contract_diagnostics_pass_for_paired_path():
    c,ref,a3,p=small_state()
    proxy,decomp=experiment.compute_reference_diagnostics(ref,c,a3,float(ref.z.mean()),p)
    _,contracts=experiment.run_single_repetition(1,ref,c,a3,float(ref.z.mean()),c.n_gold,c.n_unlabeled,p)
    checks=experiment.compute_contract_diagnostics(proxy,decomp,pd.DataFrame(contracts),c)
    assert all(x['status']=='PASS' for x in checks)

def test_summary_marks_naive_diagnostic_only():
    c,ref,a3,p=small_state()
    records,_=experiment.run_single_repetition(2,ref,c,a3,float(ref.z.mean()),c.n_gold,c.n_unlabeled,p)
    summary=experiment.summarize_results(pd.DataFrame(records))
    assert summary.loc[summary.method.eq('naive'),'reporting_status'].eq('diagnostic_only').all()
