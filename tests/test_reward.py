import torch

from awm.reward import calibrate_dose_weights, load_reward_config, reward

CFG = load_reward_config()


def r(bis=50.0, mapv=80.0, a=(0.0, 0.0), prev=None):
    a = torch.tensor([a])
    prev = a if prev is None else torch.tensor([prev])
    return float(reward(torch.tensor([[bis, mapv, 70.0]]), a, prev, CFG))


def test_zero_inside_band_at_baseline_dose():
    for bis in (40.0, 45.0, 50.0, 60.0):
        assert r(bis=bis) == 0.0


def test_penalties_monotone():
    assert r(bis=65) > r(bis=70) > r(bis=90)
    assert r(bis=35) > r(bis=30) > r(bis=10)
    assert r(mapv=65) == 0.0 and r(mapv=60) > r(mapv=50) > r(mapv=40)
    assert r(a=(0.2, 0.0)) > r(a=(0.5, 0.0)) > r(a=(0.9, 0.0))
    assert r(a=(0.0, 0.2)) > r(a=(0.0, 0.9))
    assert r(a=(0.5, 0.5), prev=(0.5, 0.5)) > r(a=(0.5, 0.5), prev=(0.3, 0.5)) > r(a=(0.5, 0.5), prev=(0.0, 0.0))


def test_linear_scales():
    assert r(bis=70) == -1.0           # 10 units outside the band / 10
    assert r(mapv=55) == -1.0          # 10 mmHg below 65 / 10


def test_calibration_dose_fraction():
    obs = torch.tensor([[75.0, 60.0, 70.0], [50.0, 80.0, 70.0]])
    act = torch.tensor([[0.4, 0.2], [0.6, 0.4]])
    new = calibrate_dose_weights(obs, act, CFG)
    comp_state = (1.5 + 0.5 + 0) / 2
    dose = new["lambda_p"] * act[:, 0].mean() + new["lambda_r"] * act[:, 1].mean()
    assert float(dose / (dose + comp_state)) == __import__("pytest").approx(CFG["dose_fraction"], rel=1e-4)
