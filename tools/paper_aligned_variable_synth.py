"""3.11 control G step with the real/synthetic split at the synthetic count.

Copied from train_paper_aligned.Task._g_step (unchanged since commit f602804)
with one change: the concatenated [synthetic, real] discriminator output is
split at N = synthetic rows instead of B = real rows. Identical whenever N == B
(one-shot mixup); required when persistent CRP yields fewer synthetic rows.
"""

import torch

from train_paper_aligned import optimizer_learning_rate


class VariableSyntheticGStepMixin:
    def _g_step(self, opt_main, waveform, label, lambda_adv_value,
                adjust=False):
        """Main encoder (M) update step.
        Encoder runs INSIDE toggle_optimizer(opt_main) so discriminator
        params are frozen via toggle and DDP only syncs encoder/loss params.
        If adjust=True, lambda_adv is dynamically adjusted by adjust_weight.
        Otherwise lambda_adv is forced to lambda_adv_value (source uses
        0.0005 during pretrain, 0.25 post-pretrain before adjust).
        """
        self.toggle_optimizer(opt_main)
        feature = self.features(waveform)
        embedding = self.model(feature)
        opt_main.zero_grad()
        amsoftmax_loss, acc, synthetic_embeddings = self.loss(embedding, label)
        amsoftmax_syn_loss, _, _ = self.loss_syn(embedding, label, flagSyn=True)

        # Single concatenated D forward (real + synthetic in one tensor).
        # The control splits at B = embedding.size(0), which assumes one
        # synthetic row per real row. Persistent CRP can skip visits, so split
        # at the synthetic count instead; identical to the control when N == B.
        N = synthetic_embeddings.size(0)
        combined = torch.cat(
            [self.normalize(synthetic_embeddings), self.normalize(embedding)], dim=0
        )
        preds = self.discriminator(combined)
        fake_preds, real_preds = preds[:N], preds[N:]
        g_loss = (self.BCE_loss(fake_preds, torch.ones_like(fake_preds))
                  + self.BCE_loss(real_preds, torch.zeros_like(real_preds)))

        if adjust:
            self.lambda_adv = lambda_adv_value
            self.lambda_adv = self.adjust_weight(amsoftmax_loss, g_loss)
        else:
            self.lambda_adv = lambda_adv_value

        total_loss = (amsoftmax_loss
                      + (1.0 / self.config['num_spk']) * amsoftmax_syn_loss
                      + self.lambda_adv * g_loss)

        self.manual_backward(total_loss)
        main_lr = optimizer_learning_rate(
            base_lr=self.learning_rate,
            update_step=int(self.main_update_count.item()),
            warmup_steps=int(self.config.get("warmup_step", 2000)),
            current_epoch=self.current_epoch,
            decay_after_epoch=self.config.get("lr_decay_after_epoch"),
            decay_gamma=float(self.config.get("lr_decay_gamma", 1.0)),
        )
        for group in opt_main.param_groups:
            group["lr"] = main_lr
        opt_main.step()
        self.main_update_count.add_(1)
        self.untoggle_optimizer(opt_main)

        self.log('am_loss', amsoftmax_loss, prog_bar=True, sync_dist=False)
        self.log('am_loss_syn', amsoftmax_syn_loss, prog_bar=True, sync_dist=False)
        self.log('acc', acc, prog_bar=True, sync_dist=False)
        self.log('g_loss', g_loss, prog_bar=True, sync_dist=False)
        self.log('lambda_adv', float(self.lambda_adv), prog_bar=False, sync_dist=False)
        self.log("model_learning_rate", main_lr, sync_dist=False)
        self.log('total_loss', total_loss, prog_bar=True, sync_dist=False)
        return total_loss
