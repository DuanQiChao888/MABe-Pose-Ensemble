"""Lab-conditioned temporal network for masked multilabel mouse-pair sequences."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.seq = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout1d(0.14),
            nn.Conv1d(width, width, 1, bias=False),
        )

    def forward(self, x):
        return x + self.seq(x)


class PoseNet(nn.Module):
    def __init__(self, features, lab_count, actions, width=80, recurrent=False):
        super().__init__()
        self.embed = nn.Embedding(lab_count, 16)
        self.input = nn.Conv1d(features + 16, width, 1, bias=False)
        self.body = nn.Sequential(*[TemporalBlock(width, d) for d in (1, 2, 4, 8, 16, 1)])
        self.rnn = nn.GRU(width, width // 2, batch_first=True, bidirectional=True) if recurrent else None
        self.output = nn.Sequential(
            nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout1d(0.10), nn.Conv1d(width, actions, 1)
        )
        nn.init.constant_(self.output[-1].bias, -2.5)

    def forward(self, x, lab):
        emb = self.embed(lab).unsqueeze(-1).expand(-1, -1, x.size(1))
        z = self.input(torch.cat([x.transpose(1, 2), emb], dim=1))
        z = self.body(z)
        if self.rnn is not None:
            with torch.autocast(z.device.type, enabled=False):
                context, _ = self.rnn(z.transpose(1, 2).float().contiguous())
            z = z + context.transpose(1, 2)
        return self.output(z).transpose(1, 2)


@torch.no_grad()
def sequence_logits(model, x, lab, chunk=1024, margin=72):
    """Return predictions without duplicate borders. Context spans the network receptive field."""
    size = x.shape[0]
    parts = []
    step = chunk - 2 * margin
    offsets = torch.arange(chunk, device=x.device) - margin
    for start in range(0, size, step * 96):
        starts = torch.arange(start, min(size, start + step * 96), step, device=x.device)
        windows = x[(starts[:, None] + offsets).clamp(0, size - 1)]
        labs = torch.full((len(starts),), lab, device=x.device, dtype=torch.long)
        outputs = model(windows, labs)[:, margin : chunk - margin].reshape(-1, model.output[-1].out_channels)
        parts.append(outputs)
    return torch.cat(parts)[:size]
