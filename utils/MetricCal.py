# Accuracy
# Precision
# Recall
# F1-score
# ROC-AUC
# EER
# FAR / FRR
import torch
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, f1_score, precision_score, roc_curve
import numpy as np

class MetricCal():
    def __init__(self, device, pair_type, threshold=None) -> None:
        self.device = device
        self.pair_type = pair_type
        self.threshold = threshold
        self.reset()
    def reset(self):
        self.y_true = []
        self.y_preds = []
        self.y_similarity = []

        self.eer = None
        self.eer_threshold = None
        
        self.loss = torch.zeros(1, device=self.device)
        self.total_batch_size = torch.zeros(1, device=self.device)
    def get_threshold(self):
        dissimilarity = 1 - np.array(self.y_similarity)

        fpr, tpr, thresholds = roc_curve(
            self.y_true,
            dissimilarity,
            pos_label=1
        )

        fnr = 1 - tpr

        eer_index = np.nanargmin(np.abs(fpr - fnr))

        self.eer = (fpr[eer_index] + fnr[eer_index]) / 2

        self.eer_threshold = thresholds[eer_index]

        if self.threshold != None:
            predictions = (
                dissimilarity >= self.threshold
            ).astype(int)
        else:
            predictions = (
                dissimilarity >= self.eer_threshold
            ).astype(int)

        self.y_preds = predictions.tolist()

        return self.eer, self.eer_threshold
    @torch.no_grad()
    def update(self, loss, embs1, embs2, embs3=None, labels=None):
        batch_size = embs1.size(0)
        self.loss += loss.detach() * batch_size
        self.total_batch_size += batch_size
        match self.pair_type:
            case 1: #Constraive Loss
                similarity = F.cosine_similarity(
                    embs1, embs2, dim=1
                )
                self.y_true.extend(labels.detach().cpu().tolist())

                self.y_similarity.extend(
                    similarity.detach().cpu().tolist()
                )
            case 2:
                postive_similarity = F.cosine_similarity(embs1, embs2, dim=1)

                negative_similarity = F.cosine_similarity(embs1, embs3, dim=1)

                self.y_true.extend([0] * batch_size) #Label positive là 0
                self.y_true.extend([1] * batch_size) #Label negative là 1

                self.y_similarity.extend(
                    (1 - postive_similarity).detach().cpu().tolist()
                )
                self.y_similarity.extend(
                    (1 - negative_similarity).detach().cpu().tolist()
                )
            case _:
                raise ValueError(
                    f"Invalid pair_type: {self.pair_type}. Expected 1 or 2."
                )
    @property
    def avg_loss(self):
        """Average loss over all accumulated batches."""
        return (self.loss / self.total_batch_size).item() if self.total_batch_size > 0 else 0.0
    
    @property
    def ROC_AUC(self):
        """
        AUC ≈ 0.5 → useless
        AUC > 0.95 → strong
        AUC > 0.99 → excellent
        """
        return roc_auc_score(
            self.y_true,
            1 - np.array(self.y_similarity),
            average="macro",
        )
    @property
    def Accuracy_score(self):
        """Accuracy score over all accumulated batches."""
        return accuracy_score(y_pred=self.y_preds, y_true=self.y_true)
    
    @property
    def Precision_score(self):
        """Accuracy score over all accumulated batches."""
        return precision_score(y_pred=self.y_preds, y_true=self.y_true, average="macro")
    
    @property
    def Recall_score(self):
        """Accuracy score over all accumulated batches."""
        return recall_score(y_pred=self.y_preds, y_true=self.y_true, average="macro")
    
    @property
    def F1_score(self):
        """Accuracy score over all accumulated batches."""
        return f1_score(y_pred=self.y_preds, y_true=self.y_true, average="macro")
    
    
    @property
    def FAR(self):
        """False Acceptance Rate."""
        y_true = np.asarray(self.y_true)
        y_pred = np.asarray(self.y_preds)

        negative_pairs = y_true == 1

        if negative_pairs.sum() == 0:
            return 0.0

        # Negative pairs incorrectly accepted as positive
        return np.mean(y_pred[negative_pairs] == 0)


    @property
    def FRR(self):
        """False Rejection Rate."""
        y_true = np.asarray(self.y_true)
        y_pred = np.asarray(self.y_preds)

        positive_pairs = y_true == 0

        if positive_pairs.sum() == 0:
            return 0.0

        # Positive pairs incorrectly rejected as negative
        return np.mean(y_pred[positive_pairs] == 1)


    @property
    def TAR(self):
        """True Acceptance Rate."""
        y_true = np.asarray(self.y_true)
        y_pred = np.asarray(self.y_preds)

        positive_pairs = y_true == 0

        if positive_pairs.sum() == 0:
            return 0.0

        # Positive pairs correctly accepted
        return np.mean(y_pred[positive_pairs] == 0)

    
    # TAR @ FAR = 1%
    # KQ: 95% (Nếu có 100 người thật xác thực thì hệ thống cho 95 người qua, 5 người không qua được)
    # (Nếu có 100 người giả xác thực thì hệ thống chỉ cho 1 người qua được)

    # TAR @ FAR = 0.1%
    # KQ: 85% (Nếu có 100 người thật xác thực thì hệ thống cho 85 người qua, 15 người không qua được)
    # (Nếu có 1000 người giả xác thực thì hệ thống chỉ cho 1 người qua được)
    
    # TAR @ FAR = 0.01%
    # KQ: 75% (Nếu có 100 người thật xác thực thì hệ thống cho 75 người qua, 25 người không qua được)
    # (Nếu có 10000 người giả xác thực thì hệ thống chỉ cho 1 người qua được)
    # (Lưu ý khi sử dụng: Nhớ chọn target_far phù hợp dựa vào số lượng negative pairs)
    def get_tar_at_far(self, target_far=0.001): #target_far chưa đổi thành phần trăm 0.01 => 1%
        y_true = np.asarray(self.y_true)
        dissimilarity = 1 - np.asarray(self.y_similarity)

        fpr, tpr, thresholds = roc_curve(
            y_true,
            -dissimilarity,
            pos_label=0
        )

        valid_indices = np.where(fpr <= target_far)[0]

        if len(valid_indices) == 0:
            return np.nan, np.nan

        best_idx = valid_indices[np.argmax(tpr[valid_indices])]

        tar = tpr[best_idx]
        threshold = -thresholds[best_idx]

        return tar, threshold
    
