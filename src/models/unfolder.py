import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from collections import defaultdict
from src.models.classifier import Classifier
from src.models.base_model import Model
from src.datasets import UnfoldingData
from src.utils.utils import load_model
from src.utils.weights import mean_logweight


class Unfolder(Model):

    def __init__(
        self,
        net,
        cls_path,
        loss="mlc",
        joint_ensembling=False,
        norm_target=False,
        freeze_classifier=True,
        logw_bound=None,
        cls_sub_path=None,
        **kwargs,
    ):
        super().__init__(net)
        self.cls_path = cls_path
        # two-classifier background subtraction (AutoDiffUnfolder only): the target is r1 - r2 with
        # r1 = exp(classifier(cls_path)) = (D + B-) / S and r2 = exp(classifier(cls_sub_path)) = B+ / S, both trained
        # with positive weights only (B = B+ - B-: background template split by the sign of its weights)
        self.cls_sub_path = cls_sub_path
        # regularisation: bounded log weights, log nu = A tanh(raw / A), i.e. nu within [e^-A, e^A]
        self.logw_bound = logw_bound

        # loss
        self.loss = loss
        self.norm_target = norm_target

        # ensembling
        self.ensembled = self.net.ensembled
        self.joint_ensembling = joint_ensembling

        # load pretrained classifier
        self.classifier, self.cfg_classifier = load_model(
            cls_path, freeze=freeze_classifier
        )
        self.params_cls = list(self.classifier.parameters())
        self.num_params_cls = sum(p.numel() for p in self.params_cls)
        self.classifier_sub = None
        if cls_sub_path is not None:
            self.classifier_sub, self.cfg_classifier_sub = load_model(cls_sub_path, freeze=freeze_classifier)
            self.num_params_cls_sub = sum(p.numel() for p in self.classifier_sub.parameters())

        # logging
        self.log_buffer = defaultdict(list)

    @property
    def lowlevel(self):
        return self.net.lowlevel

    @property
    def trainable_parameters(self):
        return (p for p in self.net.parameters() if (p.requires_grad and p.numel() > 0))

    def forward(self, batch: UnfoldingData):
        """Return the part-level data-to-sim log-likelihood ratio"""

        if self.lowlevel:
            lw = self.net(batch.z, c=batch.cond_z, mask=batch.mask_z)
        else:
            lw = self.net(batch.z)
        if self.logw_bound:
            lw = self.logw_bound * torch.tanh(lw / self.logw_bound)
        return lw


class KernelUnfolder(Unfolder):

    def __init__(
        self,
        net,
        cls_path,
        kernel_p=2,
        kernel_scale=1,
        kernel_features="raw",
        kernel_scale_median=False,
        fill_diag=None,
        kernel_normalise=False,
        swd_projections=32,
        swd_quantiles=16,
        **kwargs,
    ):

        super().__init__(net, cls_path, **kwargs)

        # kernel
        self.kernel_p = kernel_p
        self.kernel_scale = kernel_scale
        # "raw": batch.x as is (flat feature vectors); "event": point clouds [E, px, py, pz, scalars...] ->
        # per token (log(1 + pT), eta, cos phi, sin phi, scalars), flattened and standardised with the
        # statistics of the first batch (frozen), so the plain Gaussian kernel weights all inputs alike;
        # "ptE": pT and E of the muon and all jets, as they are (up to the global momentum scale of the transform);
        # "latent": pooled event embedding of the step-1 classifier (input of its output head), standardised
        # with the first batch: a metric learned along the reco-level differences of the two generators;
        # "swd": sliced Wasserstein distance between the events as point clouds (per token the standardised
        # "event" features, uniform weights over the present tokens): the tokens are projected on
        # swd_projections fixed random directions and each projected distribution is represented by its
        # quantile function on swd_quantiles levels, so the Euclidean distance of these embeddings is the
        # (Monte-Carlo) sliced 2-Wasserstein distance; permutation invariant and independent of the jet
        # multiplicity padding, and exp(-SW^2 / 2 s^2) is a positive-definite kernel
        assert kernel_features in ("raw", "event", "ptE", "latent", "swd"), kernel_features
        self.kernel_features = kernel_features
        # bandwidth = kernel_scale * median pairwise distance of the batch (high-dimensional inputs)
        self.kernel_scale_median = kernel_scale_median
        # None: zeroed diagonal (unbiased U-statistic); a value regularises towards smaller weight variance
        self.fill_diag = fill_diag
        # divide the loss by the mean off-diagonal kernel value (detached): same minimum, but a narrow bandwidth
        # (mostly K ~ 0) does not shrink the loss and its gradients towards the optimiser's epsilon
        self.kernel_normalise = kernel_normalise
        self.swd_projections = swd_projections
        self.swd_quantiles = swd_quantiles
        self.register_buffer("kernel_mean", None, persistent=False)
        self.register_buffer("kernel_std", None, persistent=False)
        self.register_buffer("kernel_tokens", None, persistent=False)
        self.register_buffer("swd_theta", None, persistent=False)
        self._latent = None
        if kernel_features == "latent":
            head = getattr(getattr(self.classifier, "net", None), "head", None)
            assert head is not None, "kernel_features=latent needs a step-1 network with a separate output head"
            head.register_forward_pre_hook(self._store_latent)

    def _store_latent(self, module, args):
        self._latent = args[0].detach()

    def _standardise(self, feats, mask=None):
        """standardise with the statistics of the first batch (frozen); mask: entries entering the statistics"""
        if self.kernel_mean is None:
            f = feats if mask is None else feats[mask]
            self.kernel_mean = f.mean(0).detach()
            self.kernel_std = f.std(0).detach().clamp(min=1e-3)
        return (feats - self.kernel_mean) / self.kernel_std

    def _token_features(self, x):
        pt = torch.hypot(x[..., 1], x[..., 2])
        valid = pt > 0
        safe_pt = torch.where(valid, pt, torch.ones_like(pt))
        eta = torch.where(valid, torch.asinh(x[..., 3] / safe_pt), torch.zeros_like(pt))
        cos_phi = torch.where(valid, x[..., 1] / safe_pt, torch.zeros_like(pt))
        sin_phi = torch.where(valid, x[..., 2] / safe_pt, torch.zeros_like(pt))
        return torch.cat([torch.stack([torch.log1p(pt), eta, cos_phi, sin_phi], -1), x[..., 4:]], -1), valid

    def _swd_embedding(self, x):
        feats, valid = self._token_features(x)  # (B, T, F), (B, T)
        feats = self._standardise(feats, valid)
        if self.swd_theta is None:
            g = torch.Generator().manual_seed(0)
            theta = torch.randn(feats.shape[-1], self.swd_projections, generator=g)
            self.swd_theta = (theta / theta.norm(dim=0, keepdim=True)).to(feats)
        proj = feats @ self.swd_theta  # (B, T, P)
        proj = torch.where(valid.unsqueeze(-1), proj, torch.full_like(proj, float("inf")))
        proj = proj.sort(dim=1).values  # present tokens first, ascending
        n = valid.sum(1).clamp(min=1)  # (B,)
        q = (torch.arange(self.swd_quantiles, device=x.device, dtype=proj.dtype) + 0.5) / self.swd_quantiles
        # quantile function of the uniform empirical distribution of the n present tokens at the levels q
        idx = (q.unsqueeze(0) * n.unsqueeze(-1)).long().clamp(max=(n - 1).unsqueeze(-1))  # (B, Q)
        quant = proj.gather(1, idx.unsqueeze(-1).expand(-1, -1, proj.shape[-1]))  # (B, Q, P)
        # Euclidean distance^2 of the flattened embeddings = mean over projections and levels = SW_2^2
        return quant.flatten(1) / (self.swd_projections * self.swd_quantiles) ** 0.5

    def kernel_inputs(self, batch):
        if self.kernel_features == "raw":
            return batch.x
        if self.kernel_features == "latent":
            assert self._latent is not None and len(self._latent) == len(batch), "classifier forward pass missing"
            h = self._latent
            if h.dim() == 3:  # ensembled head input: average over members
                h = h.mean(0)
            return self._standardise(h)
        x = batch.x
        if self.kernel_features == "swd":
            return self._swd_embedding(x)
        if self.kernel_features == "ptE":
            # unmodified pT and E of the muon and all jet slots (zero if absent); the slots are fixed by the
            # token layout [spurions, muon, met, jets...], found once from the is_mu / is_jet flags
            if self.kernel_tokens is None:
                self.kernel_tokens = ((x[..., 4] == 1) | (x[..., 6] == 1)).any(0).nonzero().squeeze(-1)
            x = x[:, self.kernel_tokens]
            return torch.stack([torch.hypot(x[..., 1], x[..., 2]), x[..., 0]], -1).flatten(1)
        feats, _ = self._token_features(x)
        return self._standardise(feats.flatten(1))

    def batch_loss(self, batch: UnfoldingData):

        # restrict to simulation only
        batch = batch[batch.labels == 0]

        # forward pass classifier
        self.classifier.eval()
        with torch.no_grad():
            lw_x = self.classifier(batch)
            if self.classifier.ensembled:

                if self.joint_ensembling:
                    # combine classifier and unfolder ensemble members elementwise
                    assert self.ensembled == self.classifier.ensembled
                else:
                    # combine the classifier ensemble: arithmetic mean of R (src.utils.weights.mean_logweight)
                    lw_x = mean_logweight(lw_x)

        # forward pass unfolder
        lw_z = self.forward(batch)

        # compute pointwise reg loss
        match self.loss:
            case "mse":
                loss_reg = lw_z.exp() - lw_x.exp()
            case "bce":
                loss_reg = (1 - (lw_z - lw_x).exp()) / (1 + lw_x.exp())
            case "mlc":
                loss_reg = 1 - (lw_z - lw_x).exp()

        # sample weights
        if batch.sample_logweights is not None:
            # normalised to the batch mean: the squared norm below scales with w^2, and with the small MC
            # weights (~1e-6 loss) the gradients fall to Adam's eps and nu barely moves (same minimum)
            w = batch.sample_logweights.exp()
            loss_reg = loss_reg * (w / w.mean()).unsqueeze(-1)
            if batch.sample_sign is not None:
                loss_reg = loss_reg * batch.sample_sign.unsqueeze(-1)

        # compute kernel matrix K (N,N)
        # assert not self.lowlevel
        u = self.kernel_inputs(batch)
        dist = torch.cdist(u, u, p=self.kernel_p)  # (N, N)
        scale = self.kernel_scale
        if self.kernel_scale_median:
            scale = scale * dist.detach().median()
            self.log_scalar(scale.unsqueeze(0), "kernel_bandwidth")
        K = torch.exp(-0.5 * dist.pow(2) / scale**2)
        if self.fill_diag is None:
            K.diagonal().zero_()
        else:
            K.fill_diagonal_(self.fill_diag)

        B = len(batch)
        norm2 = (loss_reg.transpose(-2, -1) @ K @ loss_reg).squeeze(-1) / (B * (B - 1))
        with torch.no_grad():
            k_offdiag = (K.sum() - K.diagonal().sum()) / (B * (B - 1))
        self.log_scalar(k_offdiag.unsqueeze(0), "kernel_mean_offdiag")
        if self.kernel_normalise:
            norm2 = norm2 / k_offdiag.clamp(min=1e-12)

        norm = norm2.clamp(0)  # numerical stability

        if self.net.ensembled:
            norm = norm.sum(0)  # sum over ensemble members

        # log the alternative losses
        with torch.no_grad():
            loss_mlc = (-lw_z.exp() * lw_x - (1 - lw_x.exp())) / 2
            loss_omnifold = (-lw_x.exp() * lw_z - (1 - lw_z.exp())) / 2
        self.log_scalar(loss_mlc.mean(), "loss_mlc")
        self.log_scalar(loss_omnifold.mean(), "loss_omnifold")

        self.log_scalar(loss_reg.mean(), "r2_mean")

        return norm


class AutoDiffUnfolder(Unfolder):

    def __init__(
        self,
        net,
        cls_path,
        loss="mlc",
        norm="l1",
        logw_penalty=0.0,
        condvar_penalty=0.0,
        condvar_bins=16,
        ref_path=None,
        kl_penalty=0.0,
        grad_penalty=0.0,
        sobolev_delta=0.05,
        input_noise=0.0,
        **kwargs,
    ):

        super().__init__(net, cls_path, freeze_classifier=False, **kwargs)

        # Tikhonov reference: with ref_path (a trained unfolder run, e.g. OmniFold iteration 1, whose forward gives
        # log nu_0(z)) the logw penalty pulls towards nu_0 instead of the prior: logw_penalty * Var_w(lw_z - lw_ref)
        # (centred: shape only).
        # nu_0 = E_P[R|z] carries the correction the reco level can see but nothing in its null space. The frozen
        # reference is kept outside the module tree (not saved in model.pt, not trained)
        self.ref_path = ref_path
        self._ref = None
        if ref_path is not None:
            from src.utils.utils import load_model as _load
            object.__setattr__(self, "_ref", _load(ref_path, freeze=True)[0])
        # maximum entropy: + kl_penalty * KL(P nu~ || P) = <w (nu~ log nu~ - nu~ + 1)> / <w> with nu~ = nu / <nu>_w,
        # the minimal-information choice among the valid solutions (shape only)
        self.kl_penalty = kl_penalty
        # Sobolev smoothness in z: + grad_penalty * <sum over tokens (d log nu / d s_token)^2>, s = log energy scale
        # of the token (four-momentum x e^s): sensitivity of log nu to relative changes of the particle-level
        # energies / pTs (dimensionless); estimated by a stochastic finite difference of size sobolev_delta
        self.grad_penalty = grad_penalty
        self.sobolev_delta = sobolev_delta
        # input-noise smoothing (Tikhonov via Bishop's theorem): during training each particle-level token's
        # four-momentum is scaled by (1 + input_noise * N(0, 1))
        self.input_noise = input_noise

        self.loss = loss
        self.norm = norm
        # regularisation: + logw_penalty * <lw_z^2> (MC-weighted), pulls the unfolded weights towards the prior
        self.logw_penalty = logw_penalty
        # targeted regularisation: + condvar_penalty * Var(lw_z | lw_x), the MC-weighted variance of the unfolded log
        # weights among the batch events with similar classifier output (quantile bins of lw_x). The loss only fixes
        # E[nu | x] = R(x); this penalises the spread of nu that the reco level does not constrain, without pulling the
        # mean correction towards the prior
        self.condvar_penalty = condvar_penalty
        self.condvar_bins = condvar_bins

        # the gradnorm loss differentiates the classifier twice, which only
        # the math attention kernel supports. Networks that pick their own
        # SDPA backend internally (e.g. SALTTransformer) ignore the
        # sdpa_kernel(MATH) context in batch_loss, so switch them explicitly
        for clf in (self.classifier, self.classifier_sub):
            for module in (clf.modules() if clf is not None else ()):
                if hasattr(module, "set_attn_backend"):
                    module.set_attn_backend("torch-math")
        if self.classifier_sub is not None:
            unsupported = dict(loss=self.loss != "mlc", norm=self.norm not in ("l1", "l2"), ensembled=bool(self.ensembled),
                               joint_ensembling=self.joint_ensembling, norm_target=self.norm_target,
                               condvar_penalty=bool(condvar_penalty))
            bad = [k for k, v in unsupported.items() if v]
            assert not bad, f"two-classifier subtraction (cls_sub_path) does not support: {bad}"

    def _forward_z(self, batch: UnfoldingData, z):
        if self.lowlevel:
            lw = self.net(z, c=batch.cond_z, mask=batch.mask_z)
        else:
            lw = self.net(z)
        if self.logw_bound:
            lw = self.logw_bound * torch.tanh(lw / self.logw_bound)
        return lw

    def batch_loss(self, batch: UnfoldingData):

        # restrict to simulation only
        batch = batch[batch.labels == 0]

        # forward pass unfolder (optionally on smeared / gradient-tracked particle-level inputs)
        z = batch.z
        if self.input_noise and self.training:
            z = z.clone()
            scale = 1 + self.input_noise * torch.randn(z.shape[:-1] + (1,), device=z.device, dtype=z.dtype)
            z[..., :4] = z[..., :4] * scale
        lw_z = self._forward_z(batch, z).squeeze(-1)

        if self.classifier_sub is not None:
            loss_gradnorm = self._gradnorm_subtracted(batch, lw_z) * 1e3
            return self._add_penalties(batch, z, lw_z, None, loss_gradnorm)

        # calculate gradnorm loss
        with torch.enable_grad():

            self.classifier.eval()  # disable batchnorm, dropout etc.

            # forward pass classifier
            with sdpa_kernel(SDPBackend.MATH):
                lw_x = self.classifier(batch).squeeze(-1)

            if self.classifier.ensembled:

                if self.joint_ensembling:
                    # combine classifier and unfolder ensemble members elementwise
                    assert self.ensembled == self.classifier.ensembled
                else:
                    # combine the classifier ensemble: arithmetic mean of R (src.utils.weights.mean_logweight)
                    lw_x = mean_logweight(lw_x)

            if self.norm_target:
                norm = lw_x.clone().detach().exp().mean()
                lw_x -= norm.log()  # ensure norm is precisely 1 batchwise

            # calculate regression loss
            match self.loss:

                case "mse":
                    loss_reg = (lw_z.exp() - lw_x.exp()).pow(2)
                case "bce":
                    loss_reg = (
                        (lw_z.exp() + 1) * torch.nn.functional.softplus(-lw_x) + lw_x
                    ) / 2
                case "mlc":
                    loss_reg = (-lw_z.exp() * lw_x - (1 - lw_x.exp())) / 2

            # sample weights
            if batch.sample_logweights is not None:
                loss_reg = loss_reg * batch.sample_logweights.exp()
            if batch.sample_sign is not None:
                loss_reg = loss_reg * batch.sample_sign

            if self.norm == "l2_unbiased":
                # The squared norm of a batch-AVERAGED gradient is biased:
                # E|g_B|^2 = |E g|^2 + Var(g)/B, and Var(g) depends on the
                # unfolder weights, so minimizing it shifts the solution
                # (cf. the zeroed kernel diagonal in KernelUnfolder). The
                # product of the gradients of two disjoint half-batches is
                # an unbiased estimator of |E g|^2, i.e. of the squared RKHS
                # (tangent-kernel) norm of the functional gradient.
                assert not self.ensembled, "l2_unbiased requires a non-ensembled unfolder"
                params = list(self.classifier.trainable_parameters)
                half = loss_reg.shape[-1] // 2
                g_a, g_b = (
                    torch.autograd.grad(l.mean(), params, create_graph=True, allow_unused=True)
                    for l in (loss_reg[:half], loss_reg[half : 2 * half])
                )
                loss_gradnorm = sum(
                    (a * b).sum() for a, b in zip(g_a, g_b) if a is not None and b is not None
                ) / self.num_params_cls
                loss_reg = loss_reg.mean(-1)

            else:
                # average
                batch_dim = int(bool(self.ensembled))
                loss_reg = loss_reg.mean(batch_dim)

                # take gradients (in parallel if ensembled)
                grad_outputs = (
                    torch.eye(self.ensembled, device=lw_z.device, dtype=lw_z.dtype)
                    if self.ensembled
                    else None
                )
                grads_x = torch.autograd.grad(
                    loss_reg,
                    self.classifier.trainable_parameters,
                    create_graph=True,
                    grad_outputs=grad_outputs,
                    is_grads_batched=self.ensembled,
                    allow_unused=True,
                )

        # sum gradient norms
        if self.norm != "l2_unbiased":
            match self.norm:
                case "l1":
                    norm = lambda g: g.abs()
                case "l2":
                    norm = lambda g: g.pow(2)

            loss_gradnorm = (
                sum(norm(g).sum() for g in grads_x if g is not None) / self.num_params_cls
            )

        self.log_scalar(loss_reg, "loss_reg")
        self.log_scalar(loss_gradnorm, "loss_gradnorm")

        # # log the omnifold loss
        # with torch.no_grad():
        #     loss_omnifold = (-lw_x.exp() * lw_z - (1 - lw_z.exp())) / 2
        # self.log_scalar(loss_omnifold, "loss_omnifold")

        # scale result
        loss_gradnorm = loss_gradnorm * 1e3
        if self.ensembled:
            # make lr scale independent of ensemble size
            loss_gradnorm = loss_gradnorm * self.ensembled
        return self._add_penalties(batch, z, lw_z, lw_x, loss_gradnorm)

    def _classifier_logw(self, clf, batch):
        clf.eval()  # disable batchnorm, dropout etc.
        with sdpa_kernel(SDPBackend.MATH):
            lw = clf(batch).squeeze(-1)
        return mean_logweight(lw) if clf.ensembled else lw  # arithmetic mean of R over the classifier ensemble

    def _gradnorm_subtracted(self, batch, lw_z):
        """Gradient condition of the two-classifier subtraction. With r1 = e^{f1} = (D + B-)/S, r2 = e^{f2} = B+/S
        the unfolded weights nu should satisfy, for both classifiers k (test functions = their tangent spaces),
            E_S[(r1 - r2 - nu) d f_k / d theta_k] = 0,
        i.e. sim x nu matches D - B wherever either classifier can see. These are the gradients of the MLC-type losses
            L1 = E_S[-(nu + r2) f1 + e^{f1} - 1] / 2,   d/dtheta_1 = -E_S[(r1 - r2 - nu) df1] / 2
            L2 = E_S[(nu - r1) f2 + e^{f2} - 1] / 2,    d/dtheta_2 = -E_S[(r1 - r2 - nu) df2] / 2
        (the other classifier's ratio enters as a constant). For r2 = 0 this is the single-classifier mlc loss.
        Gradient norms are normalised by each classifier's parameter count and summed."""
        nu = lw_z.exp()
        w = batch.sample_logweights.exp() if batch.sample_logweights is not None else torch.ones_like(nu)
        if batch.sample_sign is not None:
            w = w * batch.sample_sign
        with torch.enable_grad():
            f1 = self._classifier_logw(self.classifier, batch)
            f2 = self._classifier_logw(self.classifier_sub, batch)
            r1, r2 = f1.exp(), f2.exp()
            loss1 = ((-(nu + r2.detach()) * f1 + r1 - 1) / 2 * w).mean()
            loss2 = (((nu - r1.detach()) * f2 + r2 - 1) / 2 * w).mean()
            g1 = torch.autograd.grad(loss1, self.classifier.trainable_parameters, create_graph=True, allow_unused=True)
            g2 = torch.autograd.grad(loss2, self.classifier_sub.trainable_parameters, create_graph=True,
                                     allow_unused=True)
        norm = (lambda g: g.abs()) if self.norm == "l1" else (lambda g: g.pow(2))
        gn1 = sum(norm(g).sum() for g in g1 if g is not None) / self.num_params_cls
        gn2 = sum(norm(g).sum() for g in g2 if g is not None) / self.num_params_cls_sub
        with torch.no_grad():
            self.log_scalar((r2 / r1).mean(), "sub_r2_over_r1")
            self.log_scalar(((r1 - r2) < 0).float().mean(), "sub_frac_negative_target")
        self.log_scalar(gn1, "loss_gradnorm_cls1")
        self.log_scalar(gn2, "loss_gradnorm_cls2")
        self.log_scalar(gn1 + gn2, "loss_gradnorm")
        return gn1 + gn2

    def _add_penalties(self, batch, z, lw_z, lw_x, loss_gradnorm):
        if self.condvar_penalty:
            s = lw_x.detach()
            # |w| on purpose: a conditional-variance regulariser, not a yield; signed weights could
            # make the per-bin weight sums vanish or turn negative
            w = (batch.sample_logweights.exp() if batch.sample_logweights is not None else torch.ones_like(s)).detach()
            q = torch.quantile(s.float(), torch.linspace(0, 1, self.condvar_bins + 1, device=s.device)[1:-1])
            idx = torch.bucketize(s, q)
            sw = torch.zeros(self.condvar_bins, device=s.device, dtype=w.dtype).index_add_(0, idx, w)
            lz = lw_z if lw_z.dim() == 2 else lw_z.unsqueeze(0)  # (ensemble, batch)
            mean = torch.zeros(lz.shape[0], self.condvar_bins, device=s.device, dtype=lz.dtype).index_add_(1, idx, lz * w)
            mean = mean / sw.clamp(min=1e-12)
            loss_cv = ((lz - mean[:, idx]).pow(2) * w).sum(-1) / w.sum()
            loss_cv = loss_cv.sum() if self.ensembled else loss_cv.squeeze(0)
            self.log_scalar(loss_cv, "loss_condvar")
            loss_gradnorm = loss_gradnorm + self.condvar_penalty * loss_cv

        if self.logw_penalty or self.kl_penalty or self.grad_penalty:
            w = batch.sample_logweights.exp() if batch.sample_logweights is not None else torch.ones_like(lw_z[-1])
            if batch.sample_sign is not None:
                w = w * batch.sample_sign

        if self.logw_penalty:
            target = 0.0
            if self._ref is not None:
                if next(self._ref.parameters()).device != lw_z.device:
                    self._ref.to(lw_z.device)
                self._ref.eval()
                with torch.no_grad():
                    target = self._ref(batch).squeeze(-1)
                    target = target.mean(0) if target.dim() > lw_z.dim() else target
            diff = lw_z - target
            if self._ref is not None:
                # shape only: the global normalisation is fixed by the data (and nu_0 carries its own, ~3 % off)
                diff = diff - ((diff * w).sum(-1, keepdim=True) / w.sum()).detach()
            loss_pen = (diff.pow(2) * w).sum(-1) / w.sum()
            loss_pen = loss_pen.sum() if self.ensembled else loss_pen
            self.log_scalar(loss_pen, "loss_logw_penalty")
            loss_gradnorm = loss_gradnorm + self.logw_penalty * loss_pen

        if self.kl_penalty:
            # nu normalised to its batch mean: KL of the shape only (log nu has a global offset of ~-0.35 from the
            # sim/data normalisation, which the data fix and which a plain <nu log nu - nu + 1> would mostly penalise)
            mean_nu = (lw_z.exp() * w).sum(-1, keepdim=True) / w.sum()  # signed weights allowed
            lw_c = lw_z - mean_nu.clamp_min(1e-12).log()
            nu = lw_c.exp()
            loss_kl = ((nu * lw_c - nu + 1) * w).sum(-1) / w.sum()
            loss_kl = loss_kl.sum() if self.ensembled else loss_kl
            self.log_scalar(loss_kl, "loss_kl")
            loss_gradnorm = loss_gradnorm + self.kl_penalty * loss_kl

        if self.grad_penalty:
            # stochastic finite difference: each token's four-momentum x e^s, s ~ N(0, delta^2) independently;
            # E[(lw(z e^s) - lw(z))^2] / delta^2 = sum over tokens (d lw / d s_token)^2 to first order (empty slots
            # stay 0). No double backward (the SALT mass sqrt is not differentiable for massless tokens and its edge
            # features are computed without grad), and the edge path is included
            d = self.sobolev_delta
            s = d * torch.randn(z.shape[:-1] + (1,), device=z.device, dtype=z.dtype)
            z_pert = torch.cat([z[..., :4] * s.exp(), z[..., 4:]], -1)
            lw_pert = self._forward_z(batch, z_pert).squeeze(-1)
            sens = (lw_pert - lw_z).pow(2) / d**2
            loss_sob = (sens * w).sum(-1) / w.sum()
            self.log_scalar(loss_sob, "loss_sobolev")
            loss_gradnorm = loss_gradnorm + self.grad_penalty * loss_sob

        return loss_gradnorm


class OmniFolder(Unfolder):

    def __init__(
        self,
        net,
        cls_path,
        loss="mlc",
        **kwargs,
    ):

        super().__init__(net, cls_path, **kwargs)

        # loss
        self.loss = loss

    def batch_loss(self, batch: UnfoldingData):

        # restrict to simulation only
        batch = batch[batch.labels == 0]

        # forward pass unfolder
        lw_z = self.forward(batch).squeeze(-1)

        self.classifier.eval()  # disable batchnorm, dropout etc.
        with torch.no_grad():
            lw_x = self.classifier(batch).squeeze(-1)

        if self.classifier.ensembled:

            if self.joint_ensembling:
                # combine classifier and unfolder ensemble members elementwise
                assert self.ensembled == self.classifier.ensembled
            else:
                # combine the classifier ensemble: arithmetic mean of R (src.utils.weights.mean_logweight)
                lw_x = mean_logweight(lw_x)

        # calculate regression loss
        match self.loss:

            case "mse":
                loss_reg = (lw_z - lw_x).pow(2)
            case "mse2":
                loss_reg = (lw_z.exp() - lw_x.exp()).pow(2)
            case "bce":
                loss_reg = (
                    (lw_x.exp() + 1) * torch.nn.functional.softplus(-lw_z) + lw_z
                ) / 2
            case "mlc":
                loss_reg = (-lw_x.exp() * lw_z - (1 - lw_z.exp())) / 2

        # sample weights
        if batch.sample_logweights is not None:
            loss_reg = loss_reg * batch.sample_logweights.exp()
        if batch.sample_sign is not None:
            loss_reg = loss_reg * batch.sample_sign

        # average
        batch_dim = (0, 1) if self.ensembled else 0
        loss_reg = loss_reg.mean(batch_dim)
        self.log_scalar(loss_reg, "loss_reg")

        # # log the inverse regression loss
        # with torch.no_grad():
        #     loss_mlc = (-lw_z.exp() * lw_x - (1 - lw_x.exp())) / 2
        # self.log_scalar(loss_mlc, "loss_mlc")

        return loss_reg


