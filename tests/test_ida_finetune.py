"""Check the staged fine-tuning policy without downloading pretrained weights."""

import unittest
from types import SimpleNamespace

import _init_paths
import torch

from config import config, updateConfig, updateDatasetAndModelConfig
from model import getModel
from model.modelWithLoss import ModelWithLoss


class IDAFineTuneTest(unittest.TestCase):
    def make_module(self, train_ida_up, train_dla_up):
        cfg = config.clone()
        cfg.MODEL.LOAD_DIR = "unused.pt"
        cfg.MODEL.FREEZE_BACKBONE = True
        cfg.MODEL.DLA.TRAIN_DLA_UP = train_dla_up
        cfg.TRAIN.DLA_UP_LR_MULT = 0.1 if train_dla_up else 1.0
        cfg.MODEL.DLA.TRAIN_IDA_UP = train_ida_up
        cfg.TRAIN.IDA_UP_LR_MULT = 0.2 if train_ida_up else 1.0
        cfg.TRAIN.UNCERTAINTY_LOSS = True
        cfg.TRAIN.UNCERTAINTY_LR_MULT = 2.0
        cfg.TRAIN.WARM_EPOCHS = 0
        dataset = SimpleNamespace(num_categories=10)
        updateConfig(cfg, SimpleNamespace(opts=[]))
        updateDatasetAndModelConfig(cfg, dataset)
        return ModelWithLoss(getModel(cfg), cfg, None, {}, None, dataset, 1)

    def test_fusion_only_uses_predictions_and_freezes_the_proposal_heads(self):
        cfg = config.clone()
        cfg.MODEL.LOAD_DIR = "unused.pt"
        cfg.MODEL.FREEZE_BACKBONE = True
        cfg.MODEL.FRUSTUM_ADAPTIVE = True
        cfg.MODEL.K = 4
        cfg.TRAIN.UNCERTAINTY_LOSS = True
        cfg.TRAIN.FUSION_ONLY = True
        cfg.TRAIN.WARM_EPOCHS = 0
        dataset = SimpleNamespace(num_categories=10)
        updateConfig(cfg, SimpleNamespace(opts=[]))
        updateDatasetAndModelConfig(cfg, dataset)
        net = getModel(cfg)
        for name, weight in net.named_parameters():
            self.assertEqual(weight.requires_grad, name.split(".")[1] in {
                "depth2", "rotation2", "nuscenes_att", "velocity"
            } and name.startswith("detectHead_0."), name)
        head = net.detectHead_0
        features = torch.zeros(2, 64, 8, 8)
        radar = torch.zeros(2, 3, 8, 8)
        calib = torch.eye(3, 4).repeat(2, 1, 1)
        with torch.no_grad():
            training = head.train()(features, radar, calib, pc_hm=torch.ones_like(radar))
            inference = head.eval()(features, radar, calib)
        self.assertEqual(training["pc_hm"].count_nonzero().item(), 0)
        torch.testing.assert_close(training["depth2"], inference["depth2"])

    def test_freezing_and_learning_rates(self):
        for train_ida_up, train_dla_up in ((False, False), (True, False), (True, True)):
            with self.subTest(train_ida_up=train_ida_up, train_dla_up=train_dla_up):
                module = self.make_module(train_ida_up, train_dla_up)
                model = module.model
                module.train()
                module.on_train_epoch_start()
                for name, param in model.named_parameters():
                    expected = (
                        name.startswith("detectHead_0.")
                        or (train_ida_up and name.startswith("ida_up."))
                        or (train_dla_up and name.startswith("dla_up."))
                    )
                    self.assertEqual(param.requires_grad, expected, name)
                for layer in model.modules():
                    if isinstance(layer, torch.nn.BatchNorm2d):
                        self.assertFalse(layer.training)
                opt = module.configure_optimizers()["optimizer"]
                ids = [id(p) for g in opt.param_groups for p in g["params"]]
                self.assertCountEqual(ids, [id(p) for p in model.parameters()])
                rates = {g["name"]: g["lr"] for g in opt.param_groups}
                self.assertEqual(rates["default"], module.lr)
                self.assertEqual(rates["uncertainty"], module.lr * 2)
                if train_ida_up:
                    self.assertEqual(rates["ida_up"], module.lr * 0.2)
                else:
                    self.assertNotIn("ida_up", rates)
                if train_dla_up:
                    self.assertEqual(rates["dla_up"], module.lr * 0.1)
                else:
                    self.assertNotIn("dla_up", rates)


if __name__ == "__main__":
    unittest.main()
