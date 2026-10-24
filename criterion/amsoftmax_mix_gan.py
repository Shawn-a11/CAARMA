#! /usr/bin/python
# -*- encoding: utf-8 -*-
# Adapted from https://github.com/CoinCheung/pytorch-loss (MIT License)

from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import accuracy
from helper.mixup_avg import mixup_data_euc_avg

class amsoftmax_gan(nn.Module):
    def __init__(self, embedding_dim, num_classes, margin=0.2, scale=30, samples_per_class=1,
                 synthetic_anchor_policy="all", **kwargs):
        super(amsoftmax_gan, self).__init__()

        # samples_per_class=1 is the original CAARMA (one synthetic sample per anchor).
        # Larger values keep the last samples_per_class-1 detached embeddings per
        # speaker so each synthetic class gets extra samples. Rank-local is fine:
        # synthetic class ids only live inside one batch.
        self.samples_per_class = int(samples_per_class)
        # "all" is the original; "first_per_speaker" keeps one anchor per speaker.
        self.synthetic_anchor_policy = synthetic_anchor_policy
        self.synthetic_bank = {}

        self.m = margin
        self.s = scale
        self.in_feats = embedding_dim
        self.W = torch.nn.Parameter(torch.randn(embedding_dim, num_classes), requires_grad=True)
        self.ce = nn.CrossEntropyLoss()
        nn.init.xavier_normal_(self.W, gain=1)
        size = self.W.shape[1]  # The size of the diagonal matrix
        self.register_buffer("I", torch.eye(size), persistent=False)

        print('Initialised AM-Softmax m=%.3f s=%.3f'%(self.m, self.s))
        print('Embedding dim is {}, number of speakers is {}'.format(embedding_dim, num_classes))

    def forward(self, x, label=None, flagSyn=False):
        assert x.size()[0] == label.size()[0]
        assert x.size()[1] == self.in_feats
        synthetic_embeddings,  y_combined , w_combined = mixup_data_euc_avg(
            x, self.W, label, bank=self.synthetic_bank, samples_per_class=self.samples_per_class,
            anchor_policy=self.synthetic_anchor_policy,
            )
        self.last_synthetic_rows = synthetic_embeddings.shape[0]
        self.last_synthetic_classes = w_combined.shape[1]
        if flagSyn and self.samples_per_class > 1:
            # The flagSyn call happens once per training step (G step), after the
            # D step and the first G call used the same bank state; update here.
            for vector, speaker in zip(x.detach(), label.tolist()):
                self.synthetic_bank.setdefault(
                    int(speaker), deque(maxlen=self.samples_per_class - 1)).append(vector.clone())
        if flagSyn:
            
            x_combined_0 = synthetic_embeddings.to(x.device) #torch.cat((x, synthetic_embeddings), dim=0)
            w_combined_0 = w_combined.to(x.device) #torch.cat((self.W.to(x.device), w_combined.to(x.device)), dim=1)
            y_combined_0 = y_combined.to(x.device) #torch.cat((label.to(x.device), y_combined.to(x.device)), dim=0)

            x_norm = torch.norm(x_combined_0, p=2, dim=1, keepdim=True).clamp(min=1e-12)
            x_norm = torch.div(x_combined_0, x_norm)
            w_norm = torch.norm(w_combined_0, p=2, dim=0, keepdim=True).clamp(min=1e-12)
            w_norm = torch.div(w_combined_0, w_norm)
            costh = torch.mm(x_norm, w_norm)
            label_view = y_combined_0.view(-1,1) #label.view(-1, 1)
            if label_view.is_cuda: label_view = label_view.cpu()
            delt_costh = torch.zeros(costh.size()).scatter_(1, label_view, self.m)
            if x.is_cuda: delt_costh = delt_costh.cuda()
            costh_m = costh - delt_costh
            costh_m_s = self.s * costh_m
            
            loss = self.ce(costh_m_s, y_combined_0) #label)
            
            final_loss = (loss)
            acc = accuracy(costh_m_s.detach(), y_combined_0.detach(), topk=(1,))[0]
            return final_loss, acc, synthetic_embeddings
        else: 

            x_norm = torch.norm(x, p=2, dim=1, keepdim=True).clamp(min=1e-12)
            x_norm = torch.div(x, x_norm)
            w_norm = torch.norm(self.W, p=2, dim=0, keepdim=True).clamp(min=1e-12)
            w_norm = torch.div(self.W, w_norm)
            costh = torch.mm(x_norm, w_norm)
            label_view =  label.view(-1, 1)
            if label_view.is_cuda: label_view = label_view.cpu()
            delt_costh = torch.zeros(costh.size()).scatter_(1, label_view, self.m)
            if x.is_cuda: delt_costh = delt_costh.cuda()
            costh_m = costh - delt_costh
            costh_m_s = self.s * costh_m
            
            loss = self.ce(costh_m_s,  label)
            
            final_loss = (loss)
            acc = accuracy(costh_m_s.detach(), label.detach(), topk=(1,))[0]
            return final_loss, acc, synthetic_embeddings
