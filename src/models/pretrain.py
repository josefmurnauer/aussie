import torch

from src.models.base_model import Model


class MaskedFeatureReconstructor(Model):
    """
    Self-supervised MASKED FEATURE RECONSTRUCTION pretraining for a
    scalar-feature classifier backbone (e.g. WWbbMultiData's 8 fixed
    observables + MLP).

    For each event, a random subset of the (already-preprocessed)
    feature vector is corrupted (zeroed, in standardized space -- 0
    corresponds to each feature's own mean), and the SAME network
    architecture used for classification (net.dim_in == net.dim_out ==
    num_features) is trained to reconstruct the ORIGINAL, uncorrupted
    values at exactly the corrupted positions (denoising-autoencoder-
    style loss, masked MSE).

    Uses the FULL reco-level event population (sim AND data/pseudodata
    combined, labels ignored entirely) -- since no label is needed,
    this task has access to strictly MORE effective statistics than
    the downstream classification task, which is limited by whichever
    of the two populations (typically data) has fewer events.
    """

    def __init__(self, net, mask_prob=0.15):
        super().__init__(net)
        self.mask_prob = mask_prob
        self.ensembled = self.net.ensembled

    def batch_loss(self, batch):
        x = batch.x  # (N, F), preprocessed

        mask = torch.rand_like(x) < self.mask_prob  # (N, F) bool, True = corrupted
        x_corrupted = x.masked_fill(mask, 0.0)

        recon = self.net(x_corrupted)  # (N, F) or (K, N, F) if ensembled

        target = x if not self.ensembled else x.unsqueeze(0).expand(self.ensembled, -1, -1)
        mask_b = mask if not self.ensembled else mask.unsqueeze(0).expand(self.ensembled, -1, -1)

        sq_err = (recon - target) ** 2
        loss = (sq_err * mask_b).sum() / mask_b.sum().clamp(min=1)

        self.log_scalar(loss.detach(), "recon_loss")

        return loss

    def forward(self, batch):
        return self.net(batch.x)


class MaskedTokenReconstructor(Model):
    """
    Self-supervised MASKED PARTICLE RECONSTRUCTION pretraining for a
    token-based (LGATr) classifier backbone (e.g. WWbbData).

    For each event, one random REAL (non-padded) token is removed
    (excluded from mask_x, so it no longer participates in attention or
    pooling), and the network -- using the SAME architecture as the
    real classifier, but with head.dim_out=2 -- is trained to predict
    that removed particle's own (pT, E), computed directly from its
    (untouched) four-vector components.

    This is a valid regression target for an equivariant scalar output:
    pT and E are expressible as Lorentz-INVARIANT combinations given
    the fixed beam-spurion reference vectors already injected by
    LorentzTransform, so asking the network's invariant-scalar head to
    predict them is representation-theoretically consistent (unlike,
    e.g., asking it to predict a non-invariant quantity with no
    preferred-frame reference at all).

    Uses the FULL reco-level event population (sim AND data combined,
    labels ignored).
    """

    def __init__(self, net, min_tokens_to_keep=2):
        super().__init__(net)
        self.ensembled = self.net.ensembled
        self.min_tokens_to_keep = min_tokens_to_keep

    def batch_loss(self, batch):
        x = batch.x            # (N, T, C) -- [E, px, py, pz, scalars...]
        mask = batch.mask_x    # (N, T) bool

        N, T, C = x.shape

        # never remove LorentzTransform's beam-spurion reference tokens
        # (all type flags == -1): their (pT, E) is a constant, not a particle
        is_particle = mask & ~(x[..., 4:] < 0).all(-1)
        n_real = is_particle.sum(dim=1)  # (N,) number of real particles per event

        eligible = n_real > self.min_tokens_to_keep

        rand_scores = torch.rand(N, T, device=x.device)
        rand_scores = rand_scores.masked_fill(~is_particle, -1.0)  # never pick a padded/reference slot

        remove_idx = torch.zeros(N, dtype=torch.long, device=x.device)
        remove_idx[eligible] = rand_scores[eligible].argmax(dim=1)

        mask_corrupted = mask.clone()
        mask_corrupted[eligible, remove_idx[eligible]] = False

        x_masked_content = x.clone()
        x_masked_content[eligible, remove_idx[eligible]] = 0.0

        px = x[torch.arange(N), remove_idx, 1]
        py = x[torch.arange(N), remove_idx, 2]
        pt = torch.sqrt(px ** 2 + py ** 2)
        e = x[torch.arange(N), remove_idx, 0]
        target = torch.stack([pt, e], dim=-1)  # (N, 2)

        pred = self.net(x_masked_content, mask=mask_corrupted)  # (N, 2) or (K, N, 2)

        target_use = target[eligible]
        pred_use = pred[..., eligible, :] if self.ensembled else pred[eligible]

        loss = (pred_use - target_use).pow(2).mean()

        self.log_scalar(loss.detach(), "recon_loss")

        return loss

    def forward(self, batch):
        return self.net(batch.x, mask=batch.mask_x)