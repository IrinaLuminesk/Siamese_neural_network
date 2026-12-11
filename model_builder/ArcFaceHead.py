from torch.nn import functional as F
import torch.nn as nn
import torch

class ArcFaceHead(nn.Module):
    def __init__(self, embedding_dim, num_classes,
                 scale=64.0, margin=0.5):
        super().__init__()

        self.weight = nn.Parameter(
            torch.randn(num_classes, embedding_dim)
        )

        nn.init.xavier_uniform_(self.weight)

        self.scale = scale
        self.margin = margin

    def forward(self, embeddings, labels):

        cosine = F.linear(
            F.normalize(embeddings),
            F.normalize(self.weight)
        )

        theta = torch.acos(
            cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        )

        target_cosine = torch.cos(theta + self.margin)

        one_hot = F.one_hot(
            labels,
            num_classes=self.weight.shape[0]
        ).float()

        logits = cosine * (1 - one_hot) + target_cosine * one_hot

        return logits * self.scale