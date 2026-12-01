"""Synthetic recovery: a pupil trace built with a known light reflex goes
through the real per-trial metrics, which must return what was built in
(Track 1 of the validation plan, independent of MEYE and the station)."""
import numpy as np
import pandas as pd
import pytest

from plr_metrics import trial_metrics
from pupil_preprocessing import FLAG, KIN

FPS = 30.0
ONSET, OFFSET = 120.0, 180.0


def _trace(drop=0.6, tau_c=1.0, recover_to=0.9, tau_r=10.0, base=1000.0,
           noise=2.0, seed=0):
    """Area: baseline, an exponential constriction to (1 - drop) of it
    during the light, then an exponential recovery toward recover_to."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, OFFSET + 60, 1 / FPS)
    a = np.full(t.size, base)
    on = (t >= ONSET) & (t < OFFSET)
    a[on] = base * (1 - drop * (1 - np.exp(-(t[on] - ONSET) / tau_c)))
    low = base * (1 - drop * (1 - np.exp(-(OFFSET - ONSET) / tau_c)))
    post = t >= OFFSET
    a[post] = base * recover_to + (low - base * recover_to) * np.exp(
        -(t[post] - OFFSET) / tau_r)
    a = a + rng.normal(0, noise, t.size)
    return pd.DataFrame({"time_s": t, KIN: a, FLAG: 0, "pupil.score": 0.95,
                         "pupil.major_px": 2 * np.sqrt(a / np.pi)})


@pytest.mark.parametrize("drop,tau_c", [(0.6, 1.0), (0.3, 2.0), (0.8, 0.5)])
def test_constriction_and_its_timing_are_recovered(drop, tau_c):
    m = trial_metrics(_trace(drop, tau_c), 1, ONSET, OFFSET, FPS)
    assert m["response_flag"] == "ok"
    assert m["constriction_ratio"] == pytest.approx(drop, abs=0.01)
    # Half of the constriction is reached after tau * ln 2.
    assert m["t50_s"] == pytest.approx(tau_c * np.log(2), abs=0.07)


def test_recovery_after_the_light_is_recovered():
    m = trial_metrics(_trace(recover_to=0.9, tau_r=5.0), 1, ONSET, OFFSET,
                      FPS)
    # Mean of the 60 s after the light: approaches 90 % with tau 5 s.
    t = np.arange(0, 60, 1 / FPS)
    expected = np.mean(0.9 + (0.4 - 0.9) * np.exp(-t / 5.0)) * 100
    assert m["recovery_pct"] == pytest.approx(expected, abs=0.5)


def test_no_reflex_is_below_threshold():
    m = trial_metrics(_trace(drop=0.03), 1, ONSET, OFFSET, FPS)
    assert m["response_flag"] == "below_threshold"
