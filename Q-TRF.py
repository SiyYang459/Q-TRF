import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import copy
from utils.metrics import *


class QTRFTrainer:
    def __init__(
        self,
        model,
        device,
        lr,
        dataloaders,
        writer,
        epoches,
        epoch_stop,
        save_param_path,
        model_name,
        lambda_cem=0.2,
        lambda_tar=0.3,
        beta_ce_unimodal=1.0,
        zeta=0.5,
        eps=1e-8
    ):
        self.model = model
        self.device = device
        self.lr = lr
        self.dataloaders = dataloaders
        self.writer = writer
        self.epoches = epoches
        self.epoch_stop = epoch_stop
        self.save_param_path = save_param_path
        self.model_name = model_name

        self.lambda_cem = lambda_cem
        self.lambda_tar = lambda_tar
        self.beta_ce_unimodal = beta_ce_unimodal
        self.zeta = zeta
        self.eps = eps

        self.criterion = nn.CrossEntropyLoss()

    # ----------- Missing Modality Simulation -----------
    def simulate_missing_modalities(self, missing_ratio, batch_data):
        for m in self.model.modalities:
            if np.random.rand() < missing_ratio:
                if m == 'text':
                    batch_data['title_inputid'] = torch.zeros_like(batch_data['title_inputid'])
                    batch_data['title_mask'] = torch.zeros_like(batch_data['title_mask'])

                elif m == 'audio':
                    batch_data['audioframes'] = torch.zeros_like(batch_data['audioframes'])
                    batch_data['audioframes_masks'] = torch.zeros_like(batch_data['audioframes_masks'])

                elif m == 'image':
                    batch_data['frames'] = torch.zeros_like(batch_data['frames'])
                    batch_data['frames_masks'] = torch.zeros_like(batch_data['frames_masks'])

                elif m == 'video':
                    batch_data['c3d'] = torch.zeros_like(batch_data['c3d'])
                    batch_data['c3d_masks'] = torch.zeros_like(batch_data['c3d_masks'])

        return batch_data

    # ----------- Loss Functions -----------
    def loss_task(self, logits, labels):
        return self.criterion(logits, labels)

    def loss_cem(self, fused_probs, consensus_probs, modal_logits, labels):
        # KL
        L_kl = F.kl_div(
            torch.log(fused_probs + self.eps),
            consensus_probs,
            reduction="batchmean"
        )

        # unimodal CE
        ce_sum = 0
        for m in modal_logits:
            ce_sum += self.criterion(modal_logits[m], labels)
        ce_mean = ce_sum / len(modal_logits)

        return L_kl + self.beta_ce_unimodal * ce_mean

    def loss_tar(self, trust_w, modal_probs, labels):
        bs = labels.size(0)
        M = len(modal_probs)

        P = torch.stack([modal_probs[m] for m in modal_probs], dim=1)
        p_pos = P[:, :, 1]

        deltas = torch.abs(p_pos - labels.unsqueeze(1).float())
        r = F.softmax(-deltas / self.zeta, dim=1)

        L_kl_wr = F.kl_div(torch.log(trust_w + self.eps), r, reduction='batchmean')

        logP = torch.log(P + self.eps)
        conflict = 0

        for i in range(M):
            for j in range(i + 1, M):
                p_i = P[:, i, :]
                p_j = P[:, j, :]
                log_i = logP[:, i, :]
                log_j = logP[:, j, :]

                kl_ij = torch.sum(p_i * (log_i - log_j), dim=1)
                kl_ji = torch.sum(p_j * (log_j - log_i), dim=1)

                Dsym = 0.5 * (kl_ij + kl_ji)

                conflict += trust_w[:, i] * trust_w[:, j] * Dsym

        L_conflict = conflict.mean()
        L_entropy = (trust_w * torch.log(trust_w + self.eps)).sum(dim=1).mean()

        return L_kl_wr + L_conflict + L_entropy

    # ----------- Training Loop -----------
    def train(self):
        model = self.model.to(self.device)
        best_acc = 0.0
        best_state = None

        for epoch in range(1, self.epoches + 1):
            print(f"\n===== Epoch {epoch}/{self.epoches} =====")

            for phase in ['train', 'test']:
                model.train() if phase == 'train' else model.eval()

                preds = []
                labels_all = []
                running_loss = 0

                trust_collect = {m: [] for m in model.modalities}

                for batch in tqdm(self.dataloaders[phase]):
                    batch_data = {k: v.to(self.device) for k, v in batch.items()}
                    labels = batch_data["label"]

                    with torch.set_grad_enabled(phase == 'train'):
                        logits, aux = model(**batch_data)

                        fused_probs = F.softmax(logits, dim=-1)

                        L_task = self.loss_task(logits, labels)
                        L_cem = self.loss_cem(
                            fused_probs,
                            aux["consensus_probs"],
                            aux["modal_logits"],
                            labels
                        )
                        L_tar = self.loss_tar(
                            aux["trust_weights"],
                            aux["modal_probs"],
                            labels
                        )

                        loss = L_task + self.lambda_cem * L_cem + self.lambda_tar * L_tar

                        if phase == 'train':
                            self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
                            self.optimizer.zero_grad()
                            loss.backward()
                            self.optimizer.step()

                    running_loss += loss.item() * labels.size(0)

                    _, pred = torch.max(logits, 1)
                    preds.extend(pred.cpu().numpy())
                    labels_all.extend(labels.cpu().numpy())

                    w = aux["trust_weights"]
                    for i, m in enumerate(model.modalities):
                        trust_collect[m].extend(w[:, i].detach().cpu().numpy().tolist())

                # 记录 trust 权重
                if phase == 'train':
                    for m in model.modalities:
                        avg_trust = np.mean(trust_collect[m])
                        self.writer.add_scalar(f"Trust/{m}", avg_trust, epoch)

                acc = accuracy_score(labels_all, preds)
                print(phase, "ACC:", acc)

                if phase == "test" and acc > best_acc:
                    best_acc = acc
                    best_state = copy.deepcopy(model.state_dict())

        # 保存最优模型
        torch.save(best_state, f"{self.save_param_path}/{self.model_name}.pth")
        print("Best acc =", best_acc)

        self.model.load_state_dict(best_state)
        return self.test()

    # ----------- Test + Missing modality simulation -----------
    def test(self):
        print("\n===== Running standard test() =====")

        model = self.model.to(self.device)
        model.eval()

        preds, labels_all = [], []

        for batch in tqdm(self.dataloaders['test']):
            batch_data = {k: v.to(self.device) for k, v in batch.items()}
            labels = batch_data["label"]

            with torch.no_grad():
                logits, aux = model(**batch_data)

            _, pred = torch.max(logits, 1)
            preds.extend(pred.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

        res = metrics(labels_all, preds)
        print("Standard Test Result:", res)

        # ----- Missing modality experiment -----
        print("\n===== Missing-Modality Simulation =====")

        ratios = [0.1, 0.3, 0.5, 0.7]

        for r in ratios:
            print(f"\n>>> Missing Ratio = {r}")

            preds, labels_all = [], []

            for batch in tqdm(self.dataloaders['test']):
                batch_data = {k: v.to(self.device) for k, v in batch.items()}
                batch_data = self.simulate_missing_modalities(r, batch_data)

                labels = batch_data["label"]

                with torch.no_grad():
                    logits, aux = model(**batch_data)

                _, pred = torch.max(logits, 1)
                preds.extend(pred.cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

            res = metrics(labels_all, preds)
            print(f"Missing Ratio {r}: ", res)

        return res
