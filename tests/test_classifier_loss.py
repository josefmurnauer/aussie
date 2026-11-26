"""The step-1 classifier learns the ratio of weighted YIELDS, independent of the event counts:
a constant network trained with Classifier.batch_loss must converge to R = W_dat / W_sim.

Run:  python -m pytest tests/test_classifier_loss.py -q
"""
import pytest
import torch

from src.datasets import UnfoldingData
from src.models.classifier import Classifier


class ConstNet(torch.nn.Module):
    ensembled = None
    lowlevel = False

    def __init__(self):
        super().__init__()
        self.c = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.c.expand(len(x), 1)


@pytest.mark.parametrize("loss", ["bce", "mlc"])
@pytest.mark.parametrize("n_dat, n_sim, w_dat, w_sim", [
    (1000, 2000, 1.0, 1.0),   # unequal counts, unit weights
    (1000, 1000, 1.0, 2.0),   # equal counts, different weights
    (1500, 1000, 2.0, 1.0),   # both differ
])
def test_learned_ratio_is_the_yield_ratio(loss, n_dat, n_sim, w_dat, w_sim):
    torch.manual_seed(0)
    model = Classifier(ConstNet(), loss=loss)
    opt = torch.optim.Adam(model.parameters(), 0.05)
    labels = torch.cat([torch.ones(n_dat), torch.zeros(n_sim)])
    logw = torch.cat([torch.full((n_dat,), w_dat).log(), torch.full((n_sim,), w_sim).log()])
    batch = UnfoldingData(x=torch.zeros(n_dat + n_sim, 1), labels=labels, sample_logweights=logw,
                          batch_size=[n_dat + n_sim])
    for _ in range(800):
        opt.zero_grad()
        model.batch_loss(batch).backward()
        opt.step()
    assert model.net.c.exp().item() == pytest.approx(n_dat * w_dat / (n_sim * w_sim), rel=1e-2)
