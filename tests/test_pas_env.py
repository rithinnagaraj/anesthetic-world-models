import copy

import numpy as np
import pytest

pytest.importorskip("python_anesthesia_simulator")

from awm import pas_env  # noqa: E402

COV = np.array([55.0, 1.0, 172.0, 75.0, 2.0], np.float32)


def _run(pat, rates, n):
    return np.array([pas_env.step(pat, np.asarray(rates, np.float32), float(COV[3])) for _ in range(n)])


def test_rebuild_is_identical():
    a = _run(pas_env.make_patient(COV, 123), [6.0, 0.15], 120)
    b = _run(pas_env.make_patient(COV, 123), [6.0, 0.15], 120)
    c = _run(pas_env.make_patient(COV, 124), [6.0, 0.15], 120)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)  # random PK/PD differs between patients


def test_true_response_signs():
    pat = pas_env.make_patient(COV, 7)
    _run(pat, [6.0, 0.15], 180)
    base = _run(copy.deepcopy(pat), [6.0, 0.15], 30)
    p_up = _run(copy.deepcopy(pat), [9.0, 0.15], 30)
    r_up = _run(copy.deepcopy(pat), [6.0, 0.225], 30)
    assert p_up[-1, 0] < base[-1, 0] and p_up[-1, 1] < base[-1, 1]  # propofol up: BIS and MAP fall
    assert r_up[-1, 0] <= base[-1, 0] + 1e-6                         # remifentanil up: BIS not higher


def test_stimulation_shape():
    s, g = pas_env.stimulation(600, 100, 400, 5)
    assert s[:100].max() == 0 and s[110:400].min() >= 1.0 - 1e-9 and g > 0
    assert s[-1] < 0.01  # decays after the end of surgery
    s2, g2 = pas_env.stimulation(600, 100, 400, 5)
    np.testing.assert_array_equal(s, s2)
    assert g == g2
