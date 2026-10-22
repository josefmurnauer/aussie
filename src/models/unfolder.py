import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from collections import defaultdict
from src.models.classifier import Classifier
from src.models.base_model import Model
from src.datasets import UnfoldingData
from src.utils.utils import load_model


class Unfolder(Model):

    def __init__(
        self,
        net,
        cls_path,
        loss="mlc",
        joint_ensembling=False,
        norm_target=False,
        freeze_classifier=True,
        **kwargs,
    ):
        super().__init__(net)
        self.cls_path = cls_path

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
            return self.net(batch.z, c=batch.cond_z, mask=batch.mask_z)

        return self.net(batch.z)


class KernelUnfolder(Unfolder):

    def __init__(
        self,
        net,
        cls_path,
        kernel_p=2,
        kernel_scale=1,
        **kwargs,
    ):

        super().__init__(net, cls_path, **kwargs)

        # kernel
        self.kernel_p = kernel_p
        self.kernel_scale = kernel_scale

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
                    # average over classifier ensemble
                    lw_x = lw_x.mean(0)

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
            loss_reg = loss_reg * batch.sample_logweights.exp().unsqueeze(-1)
            if batch.sample_sign is not None:
                loss_reg = loss_reg * batch.sample_sign.unsqueeze(-1)

        # compute kernel matrix K (N,N)
        # assert not self.lowlevel
        dist = torch.cdist(batch.x, batch.x, p=self.kernel_p)  # (N, N)
        K = torch.exp(-0.5 * dist.pow(2) / self.kernel_scale**2)
        K.diagonal().zero_()

        B = len(batch)
        norm2 = (loss_reg.transpose(-2, -1) @ K @ loss_reg).squeeze(-1) / (B * (B - 1))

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
        **kwargs,
    ):

        super().__init__(net, cls_path, freeze_classifier=False, **kwargs)

        self.loss = loss
        self.norm = norm

        # the gradnorm loss differentiates the classifier twice, which only
        # the math attention kernel supports. Networks that pick their own
        # SDPA backend internally (e.g. SALTTransformer) ignore the
        # sdpa_kernel(MATH) context in batch_loss, so switch them explicitly
        for module in self.classifier.modules():
            if hasattr(module, "set_attn_backend"):
                module.set_attn_backend("torch-math")

    def batch_loss(self, batch: UnfoldingData):

        # restrict to simulation only
        batch = batch[batch.labels == 0]

        # forward pass unfolder
        lw_z = self.forward(batch).squeeze(-1)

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
                    # average over classifier ensemble
                    lw_x = lw_x.mean(0)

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
                # average over classifier ensemble
                lw_x = lw_x.mean(0)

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


