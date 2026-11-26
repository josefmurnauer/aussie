import torch
import torch.nn.functional as F

from src.models.base_model import Model
from src.datasets import UnfoldingData
from src.utils.weights import mean_logweight


class Classifier(Model):

    def __init__(self, net, loss="bce", aux_weight=0.0):

        super().__init__(net)

        self.loss = loss
        # weight of the auxiliary per-token task (net.aux_classes > 0, labels in batch.track_labels).
        # GN2-style: added to the training loss only; the classifier output, the validation loss
        # and early stopping use the classifier loss alone
        self.aux_weight = aux_weight
        self.ensembled = self.net.ensembled

    @property
    def lowlevel(self):
        return self.net.lowlevel

    def batch_loss(self, batch: UnfoldingData) -> torch.Tensor:

        # forward pass
        logits = self.forward(batch).squeeze(-1)

        # split by labels to handle imbalanced classes
        mask_sim = batch.labels == 0
        logits_sim = logits[..., mask_sim]  # ellipsis to handle ensembling
        logits_dat = logits[..., ~mask_sim]

        match self.loss:

            case "bce":
                loss_dat = F.binary_cross_entropy_with_logits(
                    logits_dat, torch.ones_like(logits_dat), reduction="none"
                )
                loss_sim = F.binary_cross_entropy_with_logits(
                    logits_sim, torch.zeros_like(logits_sim), reduction="none"
                )
            case "mlc":
                loss_dat = -logits_dat + (-logits_dat).exp()
                loss_sim = logits_sim + logits_sim.exp()
            case _:
                raise ValueError(f"Unknown loss {self.loss}")

        # sample weights
        if batch.sample_logweights is not None:
            sample_weights = batch.sample_logweights.exp()
            if batch.sample_sign is not None:
                sample_weights = sample_weights * batch.sample_sign
            loss_dat = loss_dat * sample_weights[~mask_sim]
            loss_sim = loss_sim * sample_weights[mask_sim]

        # ------------------------------------------------------------------
        # Per-replica bootstrap weight (see src.utils.replica.
        # attach_replica_bootstrap): only meaningful/present when training
        # a K-way ENSEMBLED classifier for data statistical uncertainty
        # estimation via replicas. Shape (N, K) -> (K, N) to align with the
        # ensemble dimension already present in `logits` (added via
        # StackedLinear's leading ensemble axis, see MLP.forward). Weight
        # is exactly 1.0 for sim events (labels==0) for every replica --
        # only the data population is bootstrap-varied per replica.
        # ------------------------------------------------------------------
        if batch.replica_weights is not None:
            replica_w = batch.replica_weights.transpose(0, 1)  # (K, N)
            loss_dat = loss_dat * replica_w[..., ~mask_sim]
            loss_sim = loss_sim * replica_w[..., mask_sim]

        # sum over the events of both classes over ONE common count (not a per-class mean): the
        # optimum is then R(x) = sum_dat w / sum_sim w at x, the ratio of weighted YIELDS, whatever
        # N_dat / N_sim are (a per-class mean learns (W_dat/N_dat) / (W_sim/N_sim)); for
        # N_dat == N_sim the expected loss equals the former (mean_dat + mean_sim) / 2
        loss = (loss_dat.sum(-1) + loss_sim.sum(-1)) / mask_sim.shape[0]
        if self.ensembled:
            loss = loss.mean(0)

        # auxiliary task: truth labels of the sim events' tokens (-1 = none)
        if self.aux_weight and getattr(self.net, "aux_classes", 0) and batch.track_labels is not None:
            labels_aux = batch.track_labels.long()
            sel = (labels_aux >= 0) & mask_sim.unsqueeze(-1)
            if sel.any():
                # the data transform prepends reference tokens (LorentzTransform): the last
                # len(labels) encoder outputs are the event's tokens
                logits_aux = self.net.aux_logits[:, -labels_aux.shape[1]:]
                loss_aux = F.cross_entropy(logits_aux[sel], labels_aux[sel])
                self.log_scalar(loss_aux, "loss_aux")
                self.log_scalar(loss, "loss_cls")
                if self.training:
                    loss = loss + self.aux_weight * loss_aux

        return loss

    def forward(self, batch: UnfoldingData) -> torch.Tensor:
        """Return the reco-level data-to-sim log-likelihood ratio"""

        if self.lowlevel:
            return self.net(batch.x, c=batch.cond_x, mask=batch.mask_x)

        return self.net(batch.x)

    def weight(self, batch: UnfoldingData) -> torch.Tensor:
        """Return the event-level data-to-sim likelihood ratio"""
        logits = self.forward(batch)
        return logits.exp()

    def prob(self, batch: UnfoldingData) -> torch.Tensor:
        """Return event-level data probabilities"""
        logits = self.forward(batch)
        return logits.sigmoid()


class EnsembleClassifier(torch.nn.Module):
    """
    Deep ensemble of independently trained classifiers (same data, different
    initialization / batch order): log R(x) = log mean_k R_k(x) (arithmetic mean of the
    ratios, src.utils.weights.mean_logweight: keeps the members' mean yield).

    Averaging reduces the training-stochasticity component of the
    classifier variance roughly by 1/K. Built from existing runs with
    make_ensemble.py (not trained directly), and loaded via
    src.utils.utils.load_model like any classifier, so a step-2 Unfolder
    can use it through `cls_path`. AutoDiffUnfolder then differentiates
    w.r.t. the parameters of ALL members, i.e. it uses the tangent kernel
    of the averaged function.
    """

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        assert all(not m.ensembled for m in self.members), (
            "EnsembleClassifier members must have non-ensembled heads"
        )
        self.ensembled = None

    @property
    def lowlevel(self):
        return self.members[0].lowlevel

    @property
    def trainable_parameters(self):
        return (p for m in self.members for p in m.trainable_parameters)

    def forward(self, batch: UnfoldingData) -> torch.Tensor:
        return mean_logweight(torch.stack([m(batch) for m in self.members]))


class PartClassifier(Classifier):

    def forward(self, batch: UnfoldingData) -> torch.Tensor:
        """Return the reco-level data-to-sim log-likelihood ratio"""

        if self.lowlevel:
            return self.net(batch.z, c=batch.cond_z, mask=batch.mask_z)

        return self.net(batch.z)