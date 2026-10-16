import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from awm import pkpd

pas = pytest.importorskip("python_anesthesia_simulator")

PATIENTS = [(55.0, 168.0, 70.0, 1), (72.0, 155.0, 52.0, 0), (31.0, 185.0, 95.0, 1)]


def _pas_run(age, h, w, sex, up, ur):
    pat = pas.Patient([age, h, w, sex], ts=10, save_data_bool=False)
    xs, bis, mp = [], [], []
    for a, b in zip(up, ur):
        pat.one_step(a, b, noise=False)
        xs.append(np.concatenate([pat.propo_pk.x, pat.remi_pk.x]))
        bis.append(float(np.ravel(pat.bis)[0]))
        mp.append(float(np.ravel(pat.map)[0]))
    return np.array(xs), np.array(bis), np.array(mp)


@pytest.mark.parametrize("patient", PATIENTS)
def test_matches_pas(patient):
    age, h, w, sex = patient
    rng = np.random.default_rng(0)
    T = 240
    up = np.abs(rng.normal(0.03, 0.02, T))
    ur = np.abs(rng.normal(0.1, 0.05, T))
    up[30] += 0.5 * w / 10  # bolus
    ref_x, ref_bis, ref_map = _pas_run(age, h, w, sex, up, ur)
    cov = torch.tensor([[age, sex, h, w, 2.0]], dtype=torch.float64)
    Ad, Bd = pkpd.system(cov, dtype=torch.float64)
    x = pkpd.simulate(torch.zeros(1, pkpd.N_STATES, dtype=torch.float64),
                      torch.tensor(np.stack([up, ur], -1)[None]), Ad, Bd)[0]
    ce = x[:, [pkpd.IDX_CE_P, pkpd.IDX_CE_R]].numpy()
    ref_ce = ref_x[:, [pkpd.IDX_CE_P, pkpd.IDX_CE_R]]
    ok = ref_ce > 1e-3
    assert np.max(np.abs(ce - ref_ce)[ok] / ref_ce[ok]) < 1e-3
    bis = pkpd.bis_bouillon(x[:, pkpd.IDX_CE_P], x[:, pkpd.IDX_CE_R]).numpy()
    assert np.max(np.abs(bis - ref_bis) / ref_bis) < 1e-3
    mp = pkpd.map_pas(x).numpy()
    assert np.max(np.abs(mp - ref_map) / ref_map) < 1e-3


def test_effect_site_from_physical_units():
    """effect_site() converts mg/kg/h and ug/kg/min to mg/s and ug/s correctly."""
    cov = torch.tensor([[50.0, 0.0, 165.0, 60.0, 2.0]], dtype=torch.float64)
    act = torch.zeros(1, 50, 2, dtype=torch.float64)
    act[..., 0] = 6.0
    act[..., 1] = 0.1
    ce = pkpd.effect_site(act, cov)
    u = torch.stack([torch.full((50,), 6.0 * 60 / 3600), torch.full((50,), 0.1 * 60 / 60)], -1)[None].double()
    Ad, Bd = pkpd.system(cov, dtype=torch.float64)
    x = pkpd.simulate(torch.zeros(1, pkpd.N_STATES, dtype=torch.float64), u, Ad, Bd)
    torch.testing.assert_close(ce, x[..., [pkpd.IDX_CE_P, pkpd.IDX_CE_R]])


def test_discretization_matches_fine_ode():
    cov = torch.tensor([[60.0, 1.0, 175.0, 80.0, 2.0]], dtype=torch.float64)
    A, Bm = pkpd.continuous_system(cov)
    A, Bm = A[0].numpy(), Bm[0].numpy()
    rng = np.random.default_rng(1)
    T = 60
    u = np.abs(rng.normal([0.03, 0.1], [0.02, 0.05], (T, 2)))
    Ad, Bd = pkpd.system(cov, dtype=torch.float64)
    xd = pkpd.simulate(torch.zeros(1, pkpd.N_STATES, dtype=torch.float64), torch.tensor(u[None]), Ad, Bd)[0].numpy()
    x = np.zeros(pkpd.N_STATES)
    for k in range(T):
        sol = solve_ivp(lambda t, y: A @ y + Bm @ u[k], (0, 10.0), x, rtol=1e-10, atol=1e-12)
        x = sol.y[:, -1]
        np.testing.assert_allclose(xd[k], x, rtol=1e-6, atol=1e-9)


def test_ke0_scale_changes_only_effect_site_speed():
    cov = torch.tensor([[50.0, 1.0, 175.0, 75.0, 2.0]], dtype=torch.float64)
    act = torch.zeros(1, 60, 2, dtype=torch.float64)
    act[:, :30, 0] = 10.0
    slow = pkpd.effect_site(act, cov, ke0_scale=torch.tensor([0.5], dtype=torch.float64))
    base = pkpd.effect_site(act, cov)
    assert slow[0, 5, 0] < base[0, 5, 0]
    A1, _ = pkpd.continuous_system(cov)
    A2, _ = pkpd.continuous_system(cov, torch.tensor([0.5], dtype=torch.float64))
    assert torch.equal(A1[:, :3, :3], A2[:, :3, :3])


def test_reference_responds_in_expected_directions():
    """Population PD: more propofol lowers BIS and MAP; more remifentanil lowers BIS."""
    cov = torch.tensor([[50.0, 1.0, 175.0, 75.0, 2.0]], dtype=torch.float64)
    def run(p, r):
        act = torch.zeros(1, 180, 2, dtype=torch.float64)
        act[..., 0], act[..., 1] = p, r
        Ad, Bd = pkpd.system(cov, dtype=torch.float64)
        x = pkpd.simulate(torch.zeros(1, pkpd.N_STATES, dtype=torch.float64),
                          pkpd.dose_rates(act, cov[:, 3:4]), Ad, Bd)[0, -1]
        return pkpd.bis_bouillon(x[pkpd.IDX_CE_P], x[pkpd.IDX_CE_R]).item(), pkpd.map_pas(x).item()
    b0, m0 = run(6.0, 0.1)
    b1, m1 = run(9.0, 0.1)
    b2, _ = run(6.0, 0.2)
    assert b1 < b0 and m1 < m0 and b2 < b0
