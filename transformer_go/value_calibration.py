"""Search-only calibration, without changing the WDL training target."""
import torch


def staged_wdl(logits, features):
    probabilities = logits.softmax(-1)
    if features.shape[-1] != 19:
        return probabilities
    # Native plane 20 is the current move number divided by the board area.
    moves = (features[:, 20, 0, 0] * 361).round()
    temperature = torch.where(moves < 180, 2., 1.5)
    decisive = probabilities[:, 0] + probabilities[:, 2]
    win = decisive * torch.sigmoid((logits[:, 2] - logits[:, 0]) / temperature)
    early = torch.stack((decisive - win, probabilities[:, 1], win), dim=-1)
    return torch.where((moves < 300)[:, None], early, probabilities)
