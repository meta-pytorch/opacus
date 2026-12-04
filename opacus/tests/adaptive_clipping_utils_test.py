#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.utils.adaptive_clipping.adaptive_clipping_utils import (
    DPTensorFastGradientAdaptiveClipping,
    PrivacyEngineAdaptiveClipping,
)
from torch.utils.data import DataLoader, TensorDataset


class DPLossFastGradientAdaptiveClippingTest(unittest.TestCase):
    """
    The multi-GPU test for adaptive clipping uses max_grad_norm=1e8, so no
    sample is ever clipped there. These tests run on CPU with a clipping bound
    that is active.
    """

    BATCH_SIZE = 16
    IN_FEATURES = 8
    NUM_CLASSES = 4
    MAX_GRAD_NORM = 1.0

    def setUp(self):
        torch.manual_seed(1)
        self.x = torch.randn(self.BATCH_SIZE, self.IN_FEATURES)
        self.y = torch.randint(0, self.NUM_CLASSES, (self.BATCH_SIZE,))
        # same batch with the first record replaced by an outlier
        self.x_neighbor = self.x.clone()
        self.x_neighbor[0] = 100 * torch.randn(self.IN_FEATURES)

    def _make_private(self, engine_cls, x, y, loss_reduction="mean", **kwargs):
        torch.manual_seed(0)
        model = nn.Linear(self.IN_FEATURES, self.NUM_CLASSES)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        data_loader = DataLoader(TensorDataset(x, y), batch_size=self.BATCH_SIZE)
        model, optimizer, criterion, _ = engine_cls().make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            criterion=nn.CrossEntropyLoss(reduction=loss_reduction),
            noise_multiplier=0.0,
            max_grad_norm=self.MAX_GRAD_NORM,
            loss_reduction=loss_reduction,
            grad_sample_mode="ghost",
            poisson_sampling=False,
            **kwargs,
        )
        return model, optimizer, criterion

    def _make_private_adaptive(self, x, y, loss_reduction="mean"):
        # learning rate 0 and min == max keep the clipping bound fixed, which
        # makes the result comparable with non-adaptive ghost clipping
        return self._make_private(
            PrivacyEngineAdaptiveClipping,
            x,
            y,
            loss_reduction=loss_reduction,
            clipbound_learning_rate=0.0,
            min_clipbound=self.MAX_GRAD_NORM,
            max_clipbound=self.MAX_GRAD_NORM,
        )

    def _clipped_grad(self, engine_cls, x, loss_reduction="mean"):
        if engine_cls is PrivacyEngineAdaptiveClipping:
            model, optimizer, criterion = self._make_private_adaptive(
                x, self.y, loss_reduction
            )
        else:
            model, optimizer, criterion = self._make_private(
                engine_cls, x, self.y, loss_reduction
            )
        optimizer.zero_grad()
        criterion(model(x), self.y).backward()
        optimizer.step()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    def test_loss_per_sample_is_not_reduced(self):
        for loss_reduction in ["mean", "sum"]:
            with self.subTest(loss_reduction=loss_reduction):
                model, _, criterion = self._make_private_adaptive(
                    self.x, self.y, loss_reduction
                )
                output = model(self.x)
                loss = criterion(output, self.y)

                self.assertIsInstance(loss, DPTensorFastGradientAdaptiveClipping)
                self.assertEqual(loss.loss_per_sample.shape, (self.BATCH_SIZE,))
                # the reduction of the wrapped criterion is only changed
                # for the duration of the call
                self.assertEqual(criterion.criterion.reduction, loss_reduction)

                expected = nn.CrossEntropyLoss(reduction=loss_reduction)(
                    output.detach(), self.y
                )
                self.assertAlmostEqual(loss.item(), expected.item(), places=5)

    def test_gradient_matches_ghost_clipping_with_fixed_clipbound(self):
        for loss_reduction in ["mean", "sum"]:
            with self.subTest(loss_reduction=loss_reduction):
                grad_ghost = self._clipped_grad(
                    PrivacyEngine, self.x_neighbor, loss_reduction
                )
                grad_adaptive = self._clipped_grad(
                    PrivacyEngineAdaptiveClipping, self.x_neighbor, loss_reduction
                )
                self.assertTrue(
                    torch.allclose(grad_adaptive, grad_ghost, atol=1e-6, rtol=1e-4)
                )

    def test_sensitivity_is_bounded_by_clipbound(self):
        # p.grad holds the sum of the clipped per-sample gradients, so
        # replacing one record can change it by at most 2 * max_grad_norm
        grad = self._clipped_grad(
            PrivacyEngineAdaptiveClipping, self.x, loss_reduction="sum"
        )
        grad_neighbor = self._clipped_grad(
            PrivacyEngineAdaptiveClipping, self.x_neighbor, loss_reduction="sum"
        )
        sensitivity = (grad - grad_neighbor).norm().item()
        self.assertLessEqual(sensitivity, 2 * self.MAX_GRAD_NORM + 1e-4)

    def test_shape_argument_for_sequence_losses(self):
        seq_len = 5
        torch.manual_seed(2)
        x = torch.randn(self.BATCH_SIZE, seq_len, self.IN_FEATURES)
        y = torch.randint(0, self.NUM_CLASSES, (self.BATCH_SIZE, seq_len))

        model, optimizer, criterion = self._make_private_adaptive(x, y)
        logits = model(x)
        loss = criterion(
            logits.view(-1, self.NUM_CLASSES), y.view(-1), shape=logits.shape
        )
        # the privacy unit is the sequence, so there is one loss per sequence
        self.assertEqual(loss.loss_per_sample.shape, (self.BATCH_SIZE,))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
