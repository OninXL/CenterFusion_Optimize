from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import sys
import torch
from torch.optim.lr_scheduler import (
    CyclicLR,
    SequentialLR,
    LambdaLR,
    MultiStepLR,
    ConstantLR,
)
from tqdm import tqdm as Tqdm
import lightning as L
import logging

from utils import AverageMeter, saveModel
from utils.logger import WandbLogger
from model.genericLoss import GenericLoss


class ModelWithLoss(L.LightningModule):
    def __init__(self, model, config, logger, ckpt, output_dir, dataset, start_epoch):
        super(ModelWithLoss, self).__init__()
        self.config = config
        self.model = model
        self.ckpt = ckpt
        self.output_dir = output_dir
        self._logger = logger
        self.dataset = dataset  # Dataset object used for evaluation and visualization
        self.start_epoch = start_epoch
        self.defrozen = config.MODEL.DEFREEZE == -1
        self.lr = config.TRAIN.LR
        self.loss_stats, self.loss = self.configure_losses(config)

    def on_after_backward(self):
        for name, param in self.named_parameters():
            if param.grad is None and param.requires_grad:
                print(name)

    def forward(self, batch, test=False):
        """
        Run the network and (unless test=True) the loss.

        Returns:
            test=True : outputs (list of dict, one per output layer)
            otherwise : outputs, total loss, loss_stats (dict of per-head losses)
        """
        outputs = self.model(
            batch["image"],
            pc_dep=batch["pc_dep"],
            calib=batch["calib_output"],
            pc_hm=batch.get("pc_hm") if self.training else None,
            radar_points=batch.get("radar_points"),
            targets=batch if self.training and max(
                self.config.TRAIN.SOFT_GT_PROB,
                self.config.TRAIN.SOFT_GT_PROB_FINAL,
            ) > 0 else None,
        )

        if test:
            return outputs

        loss, loss_stats = self.loss(outputs, batch)
        return outputs, loss, loss_stats

    def configure_optimizers(self):
        # Configure learning rate
        default_lr = {"adam": 1e-3, "sgd": 1e-2}
        start_lr = self.lr if self.lr else default_lr[self.config.TRAIN.OPTIMIZER]
        for step in self.config.TRAIN.LR_STEP:
            if self.start_epoch >= step:
                start_lr *= 0.1

        # Keep frozen parameters in the default group for scheduled unfreezing.
        special = {}
        if self.config.MODEL.SOFT_ASSOCIATION:
            special["association"] = (
                self.model.detectHead_0.association, self.config.TRAIN.ASSOCIATION_LR_MULT
            )
        if self.config.MODEL.DLA.TRAIN_DLA_UP:
            special["dla_up"] = (self.model.dla_up, self.config.TRAIN.DLA_UP_LR_MULT)
        if self.config.MODEL.DLA.TRAIN_IDA_UP:
            special["ida_up"] = (self.model.ida_up, self.config.TRAIN.IDA_UP_LR_MULT)
        if (
            not self.config.TRAIN.FUSION_ONLY
            and self.config.TRAIN.UNCERTAINTY_LOSS
            and self.config.TRAIN.UNCERTAINTY_LR_MULT != 1
        ):
            special["uncertainty"] = (
                self.model.detectHead_0.uncertainty, self.config.TRAIN.UNCERTAINTY_LR_MULT
            )
        parameters = []
        grouped = set()
        for name, (module, multiplier) in special.items():
            params = list(module.parameters())
            grouped.update(id(p) for p in params)
            parameters.append({"name": name, "params": params, "lr": start_lr * multiplier})
        parameters.insert(0, {
            "name": "default",
            "params": [
                p for p in self.model.parameters()
                if id(p) not in grouped and (p.requires_grad or not self.config.TRAIN.FUSION_ONLY)
            ],
            "lr": start_lr,
        })
        for group in parameters:
            count = sum(p.numel() for p in group["params"] if p.requires_grad)
            logging.info("Optimizer group %s: %d trainable, lr=%g", group["name"], count, group["lr"])

        # Configure optimizer
        if self.config.TRAIN.OPTIMIZER == "adam":
            self.optimizer = torch.optim.AdamW(
                parameters, start_lr, weight_decay=0.0005
            )
        elif self.config.TRAIN.OPTIMIZER == "sgd":
            self.optimizer = torch.optim.SGD(
                parameters,
                start_lr,
                momentum=0.9,
                weight_decay=0.0005,
            )
        else:
            assert 0, self.config.TRAIN.OPTIMIZER

        # Configure learning rate scheduler
        if self.config.TRAIN.LR_SCHEDULER == "CLR":
            # scheduler before defreeze
            scheduler1 = CyclicLR(
                self.optimizer,
                base_lr=self.config.TRAIN.LR / 15,
                max_lr=self.config.TRAIN.LR,
                step_size_up=5,
                cycle_momentum=False,
                mode="triangular",
            )

            # scheduler after defreeze
            scheduler2 = CyclicLR(
                self.optimizer,
                base_lr=self.config.TRAIN.LR / 15,
                max_lr=self.config.TRAIN.LR,
                step_size_up=5,
                cycle_momentum=False,
                mode="triangular2",
            )

            schedulers = [scheduler1, scheduler2]
            milestones = [self.config.MODEL.DEFREEZE]
            skip = 0
            STEP = self.config.TRAIN.LR_STEP
            for i, step in enumerate(STEP):
                if step > self.config.MODEL.DEFREEZE:
                    nextStep = (
                        STEP[i + 1] if i + 1 < len(STEP) else self.config.TRAIN.EPOCHS
                    )
                    milestones.append(step)
                    schedulers.append(
                        ConstantLR(
                            self.optimizer,
                            factor=0.1 ** (i + 1 - skip),
                            last_epoch=-1,
                            total_iters=nextStep - step + 2,
                        )
                    )
                else:
                    skip += 1

            scheduler = SequentialLR(
                self.optimizer,
                schedulers,
                milestones=milestones,
            )

        elif self.config.TRAIN.LR_SCHEDULER == "StepLR":
            # Gradual Warmup in "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour"
            # ref: https://arxiv.org/pdf/1706.02677.pdf
            WARM_EPOCHS = self.config.TRAIN.WARM_EPOCHS
            DEFREEZE = self.config.MODEL.DEFREEZE
            warmupFactor = lambda step: 0.5 ** (WARM_EPOCHS - step)
            schedulers = []
            milestones = []

            # Warmup on start
            if WARM_EPOCHS:
                schedulers.append(
                    LambdaLR(
                        self.optimizer,
                        lr_lambda=warmupFactor,
                    )
                )
                milestones.append(WARM_EPOCHS)

            # StepLR before defreeze
            if DEFREEZE > self.start_epoch:
                milestones2 = [
                    step - self.start_epoch - WARM_EPOCHS
                    for step in self.config.TRAIN.LR_STEP
                    if step < DEFREEZE
                ]
                schedulers.append(
                    MultiStepLR(
                        self.optimizer,
                        milestones=milestones2,
                        gamma=0.1,
                    )
                )
                milestones.append(DEFREEZE - self.start_epoch)

                # Warmup after defreeze
                if WARM_EPOCHS:
                    schedulers.append(
                        LambdaLR(
                            self.optimizer,
                            lr_lambda=warmupFactor,
                        )
                    )
                    milestones.append(DEFREEZE + WARM_EPOCHS - self.start_epoch)

            # StepLR after defreeze
            s4Milestones = [
                step - WARM_EPOCHS - max(DEFREEZE, self.start_epoch)
                for step in self.config.TRAIN.LR_STEP
                if step >= DEFREEZE
            ]
            schedulers.append(
                MultiStepLR(
                    self.optimizer,
                    milestones=s4Milestones,
                    gamma=0.1,
                )
            )

            # Combine all schedulers
            scheduler = SequentialLR(
                self.optimizer,
                schedulers,
                milestones=milestones,
            )

        else:
            assert 0, self.config.TRAIN.LR_SCHEDULER

        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
            },
        }

    def configure_losses(self, config):
        """
        Create generic loss functions with heads from config.

        Args:
            config: yacs config object.

        Returns:
            loss_states: list of loss names.
            loss: GenericLoss object.
        """
        loss_order = [
            "heatmap",
            "widthHeight",
            "reg",
            "depth",
            "depth2",
            "dimension",
            "rotation",
            "rotation2",
            "amodal_offset",
            "nuscenes_att",
            "velocity",
        ]
        loss_states = ["total"]
        for k in loss_order:
            if k in config.weights and config.weights[k] > 0 and k in config.heads:
                loss_states.append(k)
        loss = GenericLoss(config, self.dataset.num_categories)
        return loss_states, loss

    def resetAvgLossStats(self, mode: str) -> None:
        avgLossStats = {
            loss: AverageMeter()
            for loss in self.loss_stats
            if loss == "total" or self.config.weights[loss] > 0
        }

        if mode == "train":
            self.trainAvgLossStats = avgLossStats
        elif mode == "val":
            self.valAvgLossStats = avgLossStats

    def init_train_tqdm(self) -> Tqdm:
        return Tqdm(
            disable=self.is_disabled, dynamic_ncols=True, file=sys.stdout, smoothing=0
        )

    def init_validation_tqdm(self) -> Tqdm:
        return Tqdm(disable=self.is_disabled, dynamic_ncols=True, file=sys.stdout)

    def on_train_epoch_start(self):
        self.resetAvgLossStats("train")

        if self.config.MODEL.SOFT_ASSOCIATION:
            initial_gt_prob = self.config.TRAIN.SOFT_GT_PROB
            final_gt_prob = self.config.TRAIN.SOFT_GT_PROB_FINAL
            if final_gt_prob >= 0:
                progress = (self.current_epoch - self.start_epoch) / max(
                    self.config.TRAIN.EPOCHS - 1, 1
                )
                progress = min(max(progress, 0.0), 1.0)
                gt_probability = initial_gt_prob + progress * (
                    final_gt_prob - initial_gt_prob
                )
            else:
                gt_probability = initial_gt_prob
            self.model.detectHead_0.association.gt_probability = gt_probability
            logging.info(
                "Soft association GT proposal probability: %.3f", gt_probability
            )

        # Keep pretrained BN statistics even when fine-tuning the neck weights.
        # eval() does not disable gradients for the trainable convolutions.
        if self.config.MODEL.FREEZE_BACKBONE and (
            self.config.MODEL.DEFREEZE == -1 or self.current_epoch <= self.config.MODEL.DEFREEZE
        ):
            for module in (self.model.base, self.model.dla_up, self.model.ida_up):
                module.eval()

        if self.config.MODEL.NORM_EVAL:
            for module in self.model.base.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()

        if (
            not self.defrozen
            and self.config.MODEL.FREEZE_BACKBONE
            and self.current_epoch > self.config.MODEL.DEFREEZE
        ):
            logging.info("Defrosting model...")
            for param in self.model.parameters():
                param.requires_grad = True
            self.defrozen = True

            # Calculate number of parameters
            total_params = {"frozen": 0, "trainable": 0}
            for param in self.parameters():
                if param.requires_grad:
                    total_params["trainable"] += param.numel()
                else:
                    total_params["frozen"] += param.numel()
            logging.info(
                f"Number of parameters: {sum(total_params.values()) / 1e6:.2f}M"
            )
            logging.info(
                f"Number of trainable parameters: {total_params['trainable'] / 1e6:.2f}M"
            )

    def training_step(self, batch, batch_idx):
        output, loss, loss_stats = self(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {batch_idx}")

        for k in loss_stats.keys():
            loss_stats[k] = loss_stats[k].mean().item()

        return {"output": output, "loss": loss, "loss_stats": loss_stats}

    def on_train_epoch_end(self):
        # Save model according to save intervals
        if (
            self.config.TRAIN.SAVE_INTERVALS > 0
            and self.current_epoch % self.config.TRAIN.SAVE_INTERVALS == 0
        ):
            saveModel(
                self.ckpt,
                self.model,
                self.current_epoch,
                os.path.join(self.output_dir, f"model_{self.current_epoch}.pt"),
            )

        # Save model every epoch
        saveModel(
            self.ckpt,
            self.model,
            self.current_epoch,
            os.path.join(self.output_dir, "model_last.pt"),
        )
        WandbLogger.commit()

    def on_validation_epoch_start(self):
        self.resetAvgLossStats("val")

        if self.config.EVAL:
            return

        # Save model for prevent validation crash
        saveModel(
            self.ckpt,
            self.model,
            self.current_epoch,
            os.path.join(self.output_dir, "model_last.pt"),
        )

    def validation_step(self, batch, batch_idx):
        outputs, loss, loss_stats = self(batch)

        for output in outputs:
            if self.config.TEST.OFFICIAL_EVAL or self.config.EVAL:
                output["meta"] = batch["meta"]

        for k in loss_stats.keys():
            loss_stats[k] = loss_stats[k].mean().item()

        return {"output": outputs, "loss": loss, "loss_stats": loss_stats}

    def test_step(self, batch, batch_idx):
        outputs = self(batch, test=True)

        for output in outputs:
            output["meta"] = batch["meta"]

        return {"output": outputs}


def learningRateTest():
    import matplotlib.pyplot as plt
    from torch.optim.lr_scheduler import CyclicLR, SequentialLR, ConstantLR

    EPOCH = 230
    START_EPOCH = 1
    learningRate = 1e-3
    DEFREEZE = 100
    STEP = (90, 170, 210)

    dummyModel = torch.nn.Linear(1, 1)
    dummyOptimizer = torch.optim.Adam(dummyModel.parameters(), learningRate)

    scheduler1 = CyclicLR(
        dummyOptimizer,
        base_lr=learningRate * 0.1,
        max_lr=learningRate,
        step_size_up=5,
        cycle_momentum=False,
        mode="triangular",
    )

    scheduler2 = CyclicLR(
        dummyOptimizer,
        base_lr=learningRate * 0.1,
        max_lr=learningRate,
        step_size_up=5,
        cycle_momentum=False,
        mode="triangular2",
    )

    schedulers = [scheduler1, scheduler2]
    milestones = [DEFREEZE]
    skip = 0
    for i, step in enumerate(STEP):
        if step > DEFREEZE:
            nextStep = STEP[i + 1] if i + 1 < len(STEP) else EPOCH
            milestones.append(step)
            schedulers.append(
                ConstantLR(
                    dummyOptimizer,
                    factor=0.5 ** (i + 1 - skip),
                    last_epoch=-1,
                    total_iters=nextStep - step + 2,
                )
            )
        else:
            skip += 1

    print(f"milestones: {milestones}")
    print(f"schedulers: {schedulers}")
    scheduler = SequentialLR(
        dummyOptimizer,
        schedulers,
        milestones=milestones,
    )

    for _ in range(0, START_EPOCH):
        scheduler.step()

    lrs = []
    for _ in range(START_EPOCH, EPOCH + 1):
        scheduler.step()
        lrs.append(dummyOptimizer.param_groups[0]["lr"])

    print(f"last lr: {dummyOptimizer.param_groups[0]['lr']}")
    plt.plot(range(START_EPOCH, EPOCH + 1), lrs)
    plt.show()


if __name__ == "__main__":
    learningRateTest()
