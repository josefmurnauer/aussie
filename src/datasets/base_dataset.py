import torch

from abc import abstractmethod
from tensordict import tensorclass
from typing import Optional


@tensorclass
class UnfoldingData:
    """
    A tensorclass for holding unfolding data.
    The optional attributes are
        - "x"      : Reco-level features
        - "z"      : Particle/parton-level features
        - "labels" : Binary labels (Data=1, Sim=0)
    """

    x: Optional[torch.Tensor] = None
    z: Optional[torch.Tensor] = None
    aux_x: Optional[torch.Tensor] = None
    aux_z: Optional[torch.Tensor] = None
    cond_x: Optional[torch.Tensor] = None
    cond_z: Optional[torch.Tensor] = None
    mask_x: Optional[torch.Tensor] = None
    mask_z: Optional[torch.Tensor] = None
    labels: Optional[torch.Tensor] = None
    conds: Optional[torch.Tensor] = None
    sample_logweights: Optional[torch.Tensor] = None
    # sign (+-1) of the event weights (sample_logweights hold log|w|); None = all positive
    sample_sign: Optional[torch.Tensor] = None
    # MC sample id per event (only filled on request, e.g. for background studies)
    dsid: Optional[torch.Tensor] = None
    event_number: Optional[torch.Tensor] = None
    # int64 hash of eventNumber and the raw truth-muon pT (wwbb.truth_keys), closure-test truth tables
    truth_key: Optional[torch.Tensor] = None
    # efficiency/fake files: bit 0 pass_reco, bit 1 pass_truth, bit 2 fiducial
    event_flags: Optional[torch.Tensor] = None
    # acceptance weight delta(x) already applied to the reco weight (apply_acceptance.py); 1 otherwise
    acceptance: Optional[torch.Tensor] = None
    # per-token truth labels for an auxiliary task (e.g. reco track origin); -1 = no label
    track_labels: Optional[torch.Tensor] = None
    replica_weights: Optional[torch.Tensor] = None

    @classmethod
    @abstractmethod
    def read_omnifold(cls, path: str, device: Optional[torch.device] = None):
        pass
