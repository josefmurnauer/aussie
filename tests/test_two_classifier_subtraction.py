"""AutoDiffUnfolder two-classifier subtraction (cls_sub_path): the gradient condition
E_S[(r1 - r2 - nu) d f_k / d theta_k] = 0 for both classifiers, tested on linear toy classifiers f_k = theta_k . phi(x)."""
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.models.unfolder import AutoDiffUnfolder


class LinearClassifier(nn.Module):
    ensembled = False

    def __init__(self, theta):
        super().__init__()
        self.theta = nn.Parameter(torch.as_tensor(theta, dtype=torch.float64))

    @property
    def trainable_parameters(self):
        return (p for p in self.parameters())

    def forward(self, batch):
        return (batch.x @ self.theta).unsqueeze(-1)


def make_unfolder(theta1, theta2, norm="l1"):
    u = AutoDiffUnfolder.__new__(AutoDiffUnfolder)
    nn.Module.__init__(u)
    u.net = nn.Linear(1, 1)
    u.classifier, u.classifier_sub = LinearClassifier(theta1), LinearClassifier(theta2)
    u.num_params_cls, u.num_params_cls_sub = len(theta1), len(theta2)
    u.norm, u.log_buffer = norm, defaultdict(list)
    return u


def toy(n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.cat([torch.ones(n, 1), torch.randn(n, 2, generator=g)], 1).double()  # phi = (1, x1, x2)
    batch = SimpleNamespace(x=x, sample_logweights=None, sample_sign=None)
    return batch, torch.tensor([0.3, 0.2, -0.1]), torch.tensor([-2.0, 0.1, 0.05])


def gradient_condition(batch, nu, t1, t2):
    """the two moment vectors E_S[(r1 - r2 - nu) phi] / 2 (= -dL_k/dtheta_k)"""
    r = (batch.x @ t1.double()).exp() - (batch.x @ t2.double()).exp()
    return ((r - nu)[:, None] * batch.x).mean(0) / 2


def test_zero_when_nu_is_the_subtracted_ratio():
    batch, t1, t2 = toy()
    u = make_unfolder(t1, t2)
    r1, r2 = (batch.x @ t1.double()).exp(), (batch.x @ t2.double()).exp()
    assert (r1 > r2).all()
    loss = u._gradnorm_subtracted(batch, (r1 - r2).log())
    assert loss.item() == pytest.approx(0.0, abs=1e-12)


def test_positive_and_equal_to_the_moment_norm_otherwise():
    batch, t1, t2 = toy()
    u = make_unfolder(t1, t2)
    nu = (batch.x @ t1.double()).exp()  # r1 alone: the background is not subtracted
    loss = u._gradnorm_subtracted(batch, nu.log())
    m = gradient_condition(batch, nu, t1, t2).abs().sum()
    assert loss.item() == pytest.approx(2 * m.item() / 3, rel=1e-10)  # same moments for both classifiers, /3 params each
    assert loss.item() > 1e-3


def test_unfolder_gradient_points_to_the_subtracted_ratio():
    """minimising the loss over a log-linear nu recovers r1 - r2 where the toy allows it"""
    batch, t1, t2 = toy()
    u = make_unfolder(t1, t2, norm="l2")
    a = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a], max_iter=200, tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        opt.zero_grad()
        loss = u._gradnorm_subtracted(batch, batch.x @ a)
        loss.backward()
        return loss
    opt.step(closure)
    nu = (batch.x @ a).exp().detach()
    r = (batch.x @ t1.double()).exp() - (batch.x @ t2.double()).exp()
    assert gradient_condition(batch, nu, t1, t2).abs().max().item() < 1e-6
    assert nu.mean().item() == pytest.approx(r.mean().item(), rel=1e-6)  # normalisation: E_S[nu] = E_S[r1 - r2]


def test_reduces_to_single_classifier_mlc_without_background():
    """r2 -> 0: the classifier-1 term is the mlc gradient norm of the single-classifier unfolder (classifier 2 then
    only adds its own test functions with the same residual r1 - nu)"""
    batch, t1, _ = toy()
    u = make_unfolder(t1, torch.tensor([-50.0, 0.0, 0.0]))
    u.net.train()
    nu = torch.full((len(batch.x),), 1.1, dtype=torch.float64)
    f1 = batch.x @ t1.double()
    expected = (((f1.exp() - nu)[:, None] * batch.x).mean(0) / 2).abs().sum() / 3
    u._gradnorm_subtracted(batch, nu.log())
    assert u.log_buffer["loss_gradnorm_cls1"][-1].item() == pytest.approx(expected.item(), rel=1e-6)
