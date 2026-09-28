import os
import torch


def load_pretrained_backbone(model, pretrain_path, device, log=None, freeze=False):
    """
    Load a pretrained checkpoint's weights into `model`, matching by
    PARAMETER NAME AND SHAPE only -- any parameter whose shape doesn't
    match (typically just the final output layer, since pretraining
    uses a different dim_out than the downstream classification task)
    is silently skipped, leaving it at its freshly-initialized value.

    This implements a standard "transfer the backbone, reinitialize the
    head" pattern generically across architectures (MLP, LGATr,
    TransformerEncoder), with no architecture-specific logic required.
    """
    ckpt_path = os.path.join(pretrain_path, "model.pt")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    pretrained_state = state["model"]

    own_state = model.state_dict()
    matched = {}
    skipped = []
    for k, v in pretrained_state.items():
        if k in own_state and own_state[k].shape == v.shape:
            matched[k] = v
        else:
            skipped.append(k)

    missing_in_ckpt = [k for k in own_state if k not in matched]

    model.load_state_dict(matched, strict=False)

    if log is not None:
        log.info(
            f"Loaded pretrained backbone from {ckpt_path}: "
            f"{len(matched)}/{len(pretrained_state)} tensors matched "
            f"(name + shape) and were loaded. "
            f"Skipped (shape mismatch, e.g. final output layer): {skipped}. "
            f"Left at fresh initialization: {missing_in_ckpt}."
        )

    if freeze:
        frozen = []
        for name, p in model.named_parameters():
            if name in matched:
                p.requires_grad = False
                frozen.append(name)
        if log is not None:
            log.info(f"Froze {len(frozen)} pretrained parameter tensors for fine-tuning.")

    return model