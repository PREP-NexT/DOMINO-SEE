"""
Test fixtures for dominosee tests
"""
from pathlib import Path

import pytest
import xarray as xr


@pytest.fixture
def ds_example():
    """
    Load the raw CoinCalc Data1 series (Tmean, doyf) used for testing event extraction

    Returns
    -------
    xarray.Dataset
        Tmean and doyf with dims (location, time), including NaN years
    """
    ds = xr.load_dataset(Path(__file__).parent / "data" / "test_coincalc_paper41.nc")
    return xr.Dataset({
        "Tmean": ds.Tmean.rename(locationA="location", year="time"),
        "doyf": ds.doyf.rename(locationB="location", year="time"),
    })
