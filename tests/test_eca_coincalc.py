"""
Validate dominosee.eca against reference values from CoinCalc 2.0 (Siegmund et al., 2017,
Comput. Geosci. 98, 64-72), stored in tests/data/test_coincalc_*.nc.

Each file holds binary event series A (cause, rows) and B (effect, columns) and, per ECA parameter
set (``param``), the expected precursor/trigger counts and p-values. Expected confidence = 1 - p.
The ``paper41`` and ``paper42a`` cases reproduce Sect. 4.1 and 4.2 of the paper.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from dominosee.eca import (
    get_eca_precursor_confidence,
    get_eca_precursor_from_events,
    get_eca_trigger_confidence,
    get_eca_trigger_from_events,
)

DIMS = ("locationA", "locationB")


def _cases():
    for path in sorted((Path(__file__).parent / "data").glob("test_coincalc_*.nc")):
        ds = xr.load_dataset(path)
        for k in range(ds.sizes["param"]):
            ref = ds.isel(param=k)
            params = dict(delt=int(ref.delt), sym=bool(ref.sym), tau=int(ref.tau))
            case_id = "{}-delt{delt}-sym{sym}-tau{tau}".format(path.stem.removeprefix("test_coincalc_"), **params)
            yield pytest.param(ds, ref, params, id=case_id)


CASES = list(_cases())


def _events(ds):
    return ds.A.rename(locationA="location"), ds.B.rename(locationB="location")


@pytest.mark.parametrize("func", ["njit", "guvectorize"])
@pytest.mark.parametrize("ds,ref,params", CASES)
def test_counts_match_coincalc(ds, ref, params, func):
    eventA, eventB = _events(ds)
    prec = get_eca_precursor_from_events(eventA, eventB, func=func, **params)
    trig = get_eca_trigger_from_events(eventA, eventB, func=func, **params)
    np.testing.assert_array_equal(prec.transpose(*DIMS), ref.K_prec.transpose(*DIMS))
    np.testing.assert_array_equal(trig.transpose(*DIMS), ref.K_trig.transpose(*DIMS))


@pytest.mark.parametrize("ds,ref,params", CASES)
def test_confidence_matches_coincalc(ds, ref, params):
    # feed the reference counts so this checks only the significance test
    eventA, eventB = _events(ds)
    attrs = {"eca_params": json.dumps(params)}
    prec_conf = get_eca_precursor_confidence(ref.K_prec.assign_attrs(attrs), eventA, eventB, min_eventnum=0)
    trig_conf = get_eca_trigger_confidence(ref.K_trig.assign_attrs(attrs), eventA, eventB, min_eventnum=0)
    np.testing.assert_allclose(prec_conf.transpose(*DIMS), 1 - ref.p_prec.transpose(*DIMS), atol=1e-6)
    np.testing.assert_allclose(trig_conf.transpose(*DIMS), 1 - ref.p_trig.transpose(*DIMS), atol=1e-6)
