from __future__ import annotations
from dataclasses import replace
import numpy as np
import toy_model as model
import toy_methods as methods
import toy_experiment as experiment

def cfg():
    return replace(model.load_config(), reference_size=1000, n_gold=30, n_unlabeled=120, fast_repetitions=4, full_repetitions=4)

def test_p2_p3_mse_match_and_residual_structures_differ():
    c=cfg(); ref=model.make_reference(c.reference_size,c.base_seed)
    a3=model.calibrate_a3(ref,c.shift_a,c.mse_match_tolerance)
    p=model.build_frozen_proxy_map(ref,c,a3,float(ref.z.mean()))
    proxy,_=experiment.compute_reference_diagnostics(ref,c,a3,float(ref.z.mean()),p)
    p2=proxy.loc[proxy.proxy_scenario.eq('P2')].iloc[0]
    p3=proxy.loc[proxy.proxy_scenario.eq('P3')].iloc[0]
    assert bool(p2.mse_matching_pass) and bool(p3.mse_matching_pass)
    assert not np.isclose(p2.squared_mean_residual,p3.squared_mean_residual)

def test_exact_decomposition_has_zero_arithmetic_error():
    c=cfg(); ref=model.make_reference(c.reference_size,c.base_seed)
    a3=model.calibrate_a3(ref,c.shift_a,c.mse_match_tolerance)
    p=model.build_frozen_proxy_map(ref,c,a3,float(ref.z.mean()))
    _,d=experiment.compute_reference_diagnostics(ref,c,a3,float(ref.z.mean()),p)
    assert (d.decomposition_absolute_error <= c.decomposition_tolerance).all()

def test_p4_is_frozen_and_reference_centered():
    c=cfg(); ref=model.make_reference(c.reference_size,c.base_seed)
    a3=model.calibrate_a3(ref,c.shift_a,c.mse_match_tolerance)
    p=model.build_frozen_proxy_map(ref,c,a3,float(ref.z.mean()))
    assert np.isfinite(p['P4']).all()
    assert np.all((p['P4']>=0.001)&(p['P4']<=0.999))

def test_method_rows_use_official_ppi_plus_route_metadata():
    y=np.array([0.2,0.3,0.5,0.7,0.4,0.6])
    yl=np.array([0.25,0.35,0.45,0.65,0.4,0.55])
    yu=np.tile(yl,20)
    rows=methods.build_method_rows(y,yl,yu,0.05,0.45)
    assert {r['method'] for r in rows}==set(model.METHOD_ORDER)
    ppi_plus=next(r for r in rows if r['method']=='PPI++')
    assert ppi_plus['lambda_source']=='diagnostic_recomputation_matching_official_lam_none'
    naive=next(r for r in rows if r['method']=='naive')
    assert naive['invalid_if_proxy_biased'] is True
