import torch

import torch.nn as nn
import torch.nn.functional as F
# ArcFace
# CosFace
# SphereFace
class LossFunction(nn.Module):
    def __init__(self, pair_type, similar_type, margin) -> None:
        super(LossFunction, self).__init__()
        self.pair_type = pair_type
        self.similar_type = similar_type
        self.margin = margin

    def forward(self, embs1, embs2, embs3=None, labels=None):
        match self.pair_type:
            case 1:
                return self.Contrastive_Loss(embs1=embs1, embs2=embs2, labels=labels)
            case 2:
                return self.Triplet_Loss(embs1=embs1, embs2=embs2, embs3=embs3)
            case _:
                raise ValueError(
                    f"Invalid pair_type: {self.pair_type}. Expected 1 or 2."
                )
    def Contrastive_Loss(self, embs1, embs2, labels):
        """
        Computes Contrastive Loss
        """
        labels = labels.float()

        match self.similar_type:

            case 1:  # Euclidean
                distance = F.pairwise_distance(
                    embs1, embs2, p=2
                )

            case 2:  # Cosine
                similarity = F.cosine_similarity(
                    embs1, embs2, dim=1
                )
                distance = 1 - similarity

            case _:
                raise ValueError("Invalid similar_type")

        positive_loss = (1 - labels) * distance.pow(2)

        negative_loss = labels * F.relu(
            self.margin - distance
        ).pow(2)

        return 0.5 * (positive_loss + negative_loss).mean()
    
    def Triplet_Loss(self, embs1, embs2, embs3):
        """
        Computes Triplet Loss
        """
        match self.similar_type:
            case 1:  # Euclidean
                pos_dist = F.pairwise_distance(
                    embs1, embs2, p=2
                )

                neg_dist = F.pairwise_distance(
                    embs1, embs3, p=2
                )

            case 2:  # Cosine
                pos_similarity = F.cosine_similarity(
                    embs1, embs2, dim=1
                )

                neg_similarity = F.cosine_similarity(
                    embs1, embs3, dim=1
                )

                pos_dist = 1 - pos_similarity
                neg_dist = 1 - neg_similarity

            case _:
                raise ValueError("Invalid similar_type")

        loss = F.relu(
            pos_dist - neg_dist + self.margin
        )

        return loss.mean()
