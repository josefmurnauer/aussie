import math
import torch
import torch.nn as nn
from typing import Optional, Sequence

from salt.models import ClassAttentionPooling, Dense, GlobalAttentionPooling, Transformer
from salt.models.transformer import change_attn_backends


# ----------------------------------------------------------------------------
# Physics featurization
#
# The AUSSIE token datasets (WWbbData + WWbbTransform) hand the network
# tokens of the form [E, px, py, pz, is_mu, is_met, is_jet], with the
# four-momenta divided by a global `scale_p` and three LGATr beam-spurion
# reference tokens (all type flags == -1) prepended. That layout is tailored
# to the Lorentz-equivariant LGATr. A plain (non-equivariant) SALT
# transformer works much better on ParT-style inputs, so the tokens are
# re-featurized here, inside the network, which keeps the dataset/transform
# shared between LGATr and SALT runs (and between classifier and unfolder):
#
#   node features : log pT, log E, eta, log(1 + m) [, cos phi, sin phi]
#                   (standardized) + the one-hot type flags
#   edge features : log dR, log kT, log z, log m_ij, |dphi| (standardized)
#                   + isSelfLoop
#
# Edge features follow ParT (arXiv:2202.03772) / salt.utils.edge_features,
# but dphi is wrapped symmetrically into [-pi, pi] (salt only wraps
# dphi > pi, which is fine for its jet-relative inputs but not for the
# absolute event-level phi used here). |dphi| is added since MET has no
# meaningful eta, so dR to the MET token is not a sensible angle on its own.
# ----------------------------------------------------------------------------

NODE_FEATURES = ("log_pt", "log_e", "eta", "log1p_m")
EDGE_FEATURES = ("log_dr", "log_kt", "log_z", "log_mij", "abs_dphi")

# Standardization constants, computed on 2M Pythia sim events (reco level,
# max_jets=10) via compute_feature_stats() below. Persistent buffers, so
# trained checkpoints always carry the constants they were trained with.
NODE_SHIFT = (4.0418, 4.8210, 0.0090, 1.5592)
NODE_SCALE = (0.6410, 0.9457, 1.6533, 1.0407)
EDGE_SHIFT = (0.8602, 4.5228, -1.1453, 4.9580, 1.6970)
EDGE_SCALE = (0.5535, 0.7070, 0.3911, 0.7842, 0.9088)

EPS = 1e-6


def _kinematics(p: torch.Tensor):
    """(E, px, py, pz) [GeV] -> pt, eta, phi, E, m. Safe for zero-padded tokens."""
    e, px, py, pz = p.unbind(-1)
    pt = torch.sqrt(px**2 + py**2)
    eta = torch.asinh(pz / pt.clamp_min(EPS))
    phi = torch.atan2(py, px)
    m = torch.sqrt((e**2 - pt**2 - pz**2).clamp_min(0.0))
    return pt, eta, phi, e, m


def node_features(p: torch.Tensor, use_phi: bool = False) -> torch.Tensor:
    """Raw (unstandardized) per-token features, shape (B, T, len(NODE_FEATURES) [+2])."""
    pt, eta, phi, e, m = _kinematics(p)
    feats = [pt.clamp_min(EPS).log(), e.clamp_min(EPS).log(), eta, m.log1p()]
    if use_phi:
        feats += [phi.cos(), phi.sin()]
    return torch.stack(feats, dim=-1)


def edge_features(p: torch.Tensor) -> torch.Tensor:
    """Raw (unstandardized) pairwise features, shape (B, T, T, len(EDGE_FEATURES))."""
    pt, eta, phi, e, _ = _kinematics(p)

    dphi = phi.unsqueeze(2) - phi.unsqueeze(1)
    dphi = torch.atan2(dphi.sin(), dphi.cos())
    deta = eta.unsqueeze(2) - eta.unsqueeze(1)
    dr = torch.sqrt(deta**2 + dphi**2)

    pt_i, pt_j = pt.unsqueeze(2), pt.unsqueeze(1)
    pt_min = torch.minimum(pt_i, pt_j)

    p_sum = p.unsqueeze(2) + p.unsqueeze(1)
    m2 = p_sum[..., 0] ** 2 - (p_sum[..., 1:] ** 2).sum(-1)

    return torch.stack(
        [
            dr.clamp_min(EPS).log(),
            (pt_min * dr).clamp_min(EPS).log(),
            (pt_min / (pt_i + pt_j).clamp_min(EPS)).clamp_min(EPS).log(),
            0.5 * m2.clamp_min(EPS).log(),
            dphi.abs(),
        ],
        dim=-1,
    )


def compute_feature_stats(path_sim: str, max_jets: int = 3, num: int = 2_000_000):
    """
    Compute mean/std of the raw node and edge features on reco-level sim,
    to paste into NODE_SHIFT/NODE_SCALE/EDGE_SHIFT/EDGE_SCALE above.

    Usage:
        python -c "
        from src.networks.salt import compute_feature_stats
        compute_feature_stats('/scratch/mjosef/Unfolding/aussie/data/sim')
        "
    """
    from src.datasets.wwbb import (
        PARTICLE_BRANCHES, RECO_BRANCHES, _build_tokens, _load_arrays,
        _needed_columns, _resolve_paths,
    )

    paths = _resolve_paths(path_sim)
    columns = list(dict.fromkeys(
        _needed_columns(RECO_BRANCHES) + _needed_columns(PARTICLE_BRANCHES)
    ))
    arrays, _ = _load_arrays(paths, columns, num=num)
    x, mask, _ = _build_tokens(arrays, RECO_BRANCHES, max_jets, len(arrays))

    p = x[..., :4]
    nodes = node_features(p)[mask]
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1)
    pair_mask &= ~torch.eye(mask.shape[1], dtype=torch.bool)
    edges = torch.cat([edge_features(p[i : i + 100_000])[pair_mask[i : i + 100_000]]
                       for i in range(0, len(p), 100_000)])

    def fmt(t):
        return "(" + ", ".join(f"{v:.4f}" for v in t.tolist()) + ")"

    print("Paste into src/networks/salt.py:\n")
    print(f"NODE_SHIFT = {fmt(nodes.mean(0))}")
    print(f"NODE_SCALE = {fmt(nodes.std(0))}")
    print(f"EDGE_SHIFT = {fmt(edges.mean(0))}")
    print(f"EDGE_SCALE = {fmt(edges.std(0))}")


# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------

class SALTTransformer(nn.Module):
    """
    SALT (ATLAS FTAG) transformer encoder adapted to the AUSSIE network
    interface, i.e. forward(x, c=None, mask=None) -> (B, dim_out), with
    `lowlevel=True` and `ensembled` taken from the head.

    Architecture (GN2/ParT-style, built from salt.models primitives):

        tokens --featurize--> InitNet (salt Dense) --> salt Transformer
               [--edge featurize--> edge Dense --> EdgeAttention bias]
            --> pooling (masked mean | global attention | class attention)
            --> AUSSIE MLP head (supports K-way ensembling)

    Input
        x    : (B, T, 4 + n_flags) tokens [E, px, py, pz, flags...], momenta
               in units of `momentum_scale` GeV (WWbbTransform's scale_p)
        mask : (B, T) bool, True = valid token (AUSSIE convention)

    Tokens whose type flags are ALL negative (LGATr beam-spurion
    reference tokens from LorentzTransform) are masked out when
    `drop_reference_tokens` is set.

    Set `edge_embed_dim > 0` to enable ParT-style pairwise interaction
    features. EdgeAttention is pure matmul/softmax, so it also supports
    the double backward needed by AutoDiffUnfolder.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_blocks: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        init_hidden_layers: Sequence[int] = (128,),
        activation: str = "SiLU",
        gated: bool = True,
        norm: str = "LayerNorm",
        norm_type: str = "pre",
        attn_type: str = "torch-math",
        ls_init: Optional[float] = None,
        drop_path: float = 0.0,
        dropout: float = 0.0,
        num_registers: int = 1,
        drop_registers: bool = True,
        edge_embed_dim: int = 0,
        edge_hidden_layers: Sequence[int] = (32,),
        update_edges: bool = False,
        edge_gate: bool = False,
        talking_heads: bool = False,
        pooling: str = "class_attention",
        pool_layers: int = 2,
        use_phi: bool = False,
        num_flags: int = 3,
        momentum_scale: float = 226.4290,
        drop_reference_tokens: bool = True,
        head: Optional[nn.Module] = None,
        aux_classes: int = 0,
    ):
        super().__init__()

        self.head = head
        self.ensembled = self.head.ensembled if self.head is not None else None
        self.lowlevel = True

        self.use_phi = use_phi
        self.momentum_scale = momentum_scale
        self.drop_reference_tokens = drop_reference_tokens
        self.edge_embed_dim = edge_embed_dim
        self.pooling = pooling

        self.register_buffer("node_shift", torch.tensor(NODE_SHIFT))
        self.register_buffer("node_scale", torch.tensor(NODE_SCALE))
        self.register_buffer("edge_shift", torch.tensor(EDGE_SHIFT))
        self.register_buffer("edge_scale", torch.tensor(EDGE_SCALE))

        # initial per-token embedding
        dim_node = len(NODE_FEATURES) + 2 * use_phi + num_flags
        self.init_net = Dense(
            input_size=dim_node,
            output_size=embed_dim,
            hidden_layers=list(init_hidden_layers),
            activation=activation,
        )

        # optional pairwise embedding
        attn_kwargs = {"num_heads": num_heads, "dropout": dropout}
        if edge_embed_dim > 0:
            self.edge_net = Dense(
                input_size=len(EDGE_FEATURES) + 1,  # + isSelfLoop
                output_size=edge_embed_dim,
                hidden_layers=list(edge_hidden_layers),
                activation=activation,
            )
            attn_kwargs |= {"edge_gate": edge_gate, "talking_heads": talking_heads}

        dense_kwargs = {
            "hidden_dim": int(embed_dim * mlp_ratio),
            "activation": activation,
            "gated": gated,
            "dropout": dropout,
        }

        self.encoder = Transformer(
            num_layers=num_blocks,
            embed_dim=embed_dim,
            norm=norm,
            norm_type=norm_type,
            attn_type=attn_type,
            do_final_norm=True,
            num_registers=num_registers,
            drop_registers=drop_registers,
            edge_embed_dim=edge_embed_dim,
            update_edges=update_edges,
            drop_path=drop_path,
            ls_init=ls_init,
            dense_kwargs=dense_kwargs,
            attn_kwargs=attn_kwargs,
        )

        # auxiliary per-token head (GN2-style, e.g. track origin): own MLP on the shared encoder
        # output; its logits are kept in self.aux_logits for an auxiliary loss, the event output
        # (classifier / unfolder) is unchanged
        self.aux_classes = aux_classes
        self.aux_logits = None
        if aux_classes:
            assert drop_registers, "the auxiliary head needs one encoder output per input token"
            self.aux_head = Dense(input_size=embed_dim, output_size=aux_classes,
                                  hidden_layers=[embed_dim], activation=activation)

        match pooling:
            case "mean":
                self.pool = None
            case "attention":
                self.pool = GlobalAttentionPooling(embed_dim)
            case "class_attention":
                self.pool = ClassAttentionPooling(
                    embed_dim,
                    num_layers=pool_layers,
                    ls_init=ls_init,
                    norm=norm,
                    dense_kwargs=dense_kwargs,
                    attn_kwargs={"num_heads": num_heads, "dropout": dropout,
                                 "attn_type": attn_type},
                )
            case _:
                raise ValueError(f"Unknown pooling '{pooling}'")

    def set_attn_backend(self, backend: str):
        """Switch every SDPA attention module to `backend`. AutoDiffUnfolder
        uses this to force "torch-math" on a loaded classifier, because
        salt's torch_attn opens its own sdpa_kernel context (overriding any
        outer one) and the efficient/flash kernels lack double backward.
        EdgeAttention is always plain math and needs no switch."""
        if self.edge_embed_dim == 0:
            self.encoder.set_backend(backend)
        if self.pool is not None:
            change_attn_backends(self.pool, backend)

    def featurize(self, x: torch.Tensor):
        p = x[..., :4] * self.momentum_scale
        flags = x[..., 4:]
        nodes = (node_features(p, self.use_phi) - self._node_shift()) / self._node_scale()
        return p, torch.cat([nodes, flags], dim=-1)

    def _node_shift(self):
        return torch.cat([self.node_shift, self.node_shift.new_zeros(2 * self.use_phi)])

    def _node_scale(self):
        return torch.cat([self.node_scale, self.node_scale.new_ones(2 * self.use_phi)])

    @torch.no_grad()
    def edge_inputs(self, p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Standardized edge features + isSelfLoop, zeroed on the diagonal and
        on any pair involving a padded token. Parameter-free, so computed
        without grad."""
        edges = (edge_features(p) - self.edge_shift) / self.edge_scale
        eye = torch.eye(p.shape[1], dtype=torch.bool, device=p.device)
        valid = mask.unsqueeze(2) & mask.unsqueeze(1) & ~eye
        edges = edges * valid.unsqueeze(-1)
        self_loop = eye.expand(p.shape[0], -1, -1).unsqueeze(-1).to(edges.dtype)
        return torch.cat([edges, self_loop], dim=-1)

    def forward(self, x, c=None, mask=None):
        if c is not None:
            raise RuntimeError("SALTTransformer does not support conditional inputs.")

        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if self.drop_reference_tokens:
            mask = mask & ~(x[..., 4:] < 0).all(-1)

        p, nodes = self.featurize(x)
        nodes = nodes * mask.unsqueeze(-1)
        h = self.init_net(nodes)

        kwargs = {}
        if self.edge_embed_dim > 0:
            kwargs["edge_x"] = self.edge_net(self.edge_inputs(p, mask))

        # salt convention: True = padding
        h, pad_mask = self.encoder(h, pad_mask=~mask, **kwargs)
        if self.aux_classes:
            self.aux_logits = self.aux_head(h)

        if self.pool is None:
            valid = ~pad_mask
            h = (h * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        else:
            h = self.pool({"tokens": h}, pad_mask={"tokens": pad_mask})

        if self.head is not None:
            h = self.head(h)

        return h
