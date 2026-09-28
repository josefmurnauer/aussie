import torch

from src.experiments.training import TrainingExperiment


class PretrainingExperiment(TrainingExperiment):
    """
    Self-supervised pretraining of a classifier backbone, via masked
    feature/particle reconstruction (see src.models.pretrain), using
    the FULL reco-level event population (sim + data/pseudodata
    combined, labels ignored -- see the relevant Model subclasses'
    batch_loss for why this is valid and gives more effective
    statistics than the downstream classification task).

    The resulting checkpoint's backbone weights (all layers except the
    final, shape-mismatched output layer) can be loaded into a REAL
    classifier via `pretrain_path` in cls.yaml -- see
    src.utils.pretrain.load_pretrained_backbone, invoked automatically
    from TrainingExperiment.init_model when cfg.pretrain_path is set.
    """

    @torch.inference_mode()
    def evaluate(self, dataloader, tag=None):
        # No meaningful "predictions" to save for a pretraining task --
        # the checkpoint (model.pt) itself is the useful output.
        return {}

    def plot(self):
        self.log.info(
            "PretrainingExperiment has no dedicated plots -- monitor "
            "reconstruction loss via TensorBoard (epoch_loss_train / "
            "epoch_loss_val). The resulting model.pt checkpoint in this "
            "run's directory is the useful output; point a "
            "ClassificationExperiment's `pretrain_path` at this "
            "directory to transfer the pretrained backbone weights."
        )