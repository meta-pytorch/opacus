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
from unittest.mock import patch

import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from opacus import GradSampleModule, PrivacyEngine
from opacus.optimizers.ddp_perlayeroptimizer import DistributedPerLayerOptimizer
from opacus.utils.batch_memory_manager import BatchMemoryManager
from torch.utils.data import DataLoader, TensorDataset


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(5, 1)

    def forward(self, x):
        return self.fc(x)


class BatchMemoryManagerTest(unittest.TestCase):
    GSM_MODE = "hooks"

    def setUp(self) -> None:
        self.data_size = 256
        self.inps = torch.randn(self.data_size, 5)
        self.tgts = torch.randn(
            self.data_size,
        )

        self.dataset = TensorDataset(self.inps, self.tgts)

    def _init_training(self, batch_size=10, **data_loader_kwargs):
        model = Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        data_loader = DataLoader(
            self.dataset, batch_size=batch_size, **data_loader_kwargs
        )

        return model, optimizer, data_loader

    @given(
        num_workers=st.integers(0, 4),
        pin_memory=st.booleans(),
        batch_size=st.sampled_from([8, 16, 64]),
        max_physical_batch_size=st.sampled_from([4, 8]),
    )
    @settings(suppress_health_check=list(HealthCheck), deadline=60000)
    def test_basic(
        self,
        num_workers: int,
        pin_memory: bool,
        batch_size: int,
        max_physical_batch_size: int,
    ):
        batches_per_step = max(1, batch_size // max_physical_batch_size)
        model, optimizer, data_loader = self._init_training(
            num_workers=num_workers,
            pin_memory=pin_memory,
            batch_size=batch_size,
        )

        privacy_engine = PrivacyEngine()
        model, optimizer, data_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
            poisson_sampling=False,
            grad_sample_mode=self.GSM_MODE,
        )
        with BatchMemoryManager(
            data_loader=data_loader,
            max_physical_batch_size=max_physical_batch_size,
            optimizer=optimizer,
        ) as new_data_loader:
            self.assertEqual(len(data_loader), len(data_loader.dataset) // batch_size)
            self.assertEqual(
                len(new_data_loader),
                len(data_loader.dataset) // max_physical_batch_size,
            )
            weights_before = torch.clone(model._module.fc.weight)
            for i, (x, y) in enumerate(new_data_loader):
                self.assertTrue(x.shape[0] <= max_physical_batch_size)

                out = model(x)
                loss = (y - out).mean()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if (i + 1) % batches_per_step > 0:
                    self.assertTrue(
                        torch.allclose(model._module.fc.weight, weights_before)
                    )
                else:
                    self.assertFalse(
                        torch.allclose(model._module.fc.weight, weights_before)
                    )
                    weights_before = torch.clone(model._module.fc.weight)

    @unittest.skip("Incompatible with the new empty batch handling")
    @given(
        num_workers=st.integers(0, 4),
        pin_memory=st.booleans(),
    )
    @settings(suppress_health_check=list(HealthCheck), deadline=60000)
    def test_empty_batch(
        self,
        num_workers: int,
        pin_memory: bool,
    ):
        batch_size = 2
        max_physical_batch_size = 10
        torch.manual_seed(30)

        model, optimizer, data_loader = self._init_training(
            num_workers=num_workers,
            pin_memory=pin_memory,
            batch_size=batch_size,
        )

        privacy_engine = PrivacyEngine()
        model, optimizer, data_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=0.0,
            max_grad_norm=1e5,
            poisson_sampling=True,
            grad_sample_mode=self.GSM_MODE,
        )
        with BatchMemoryManager(
            data_loader=data_loader,
            max_physical_batch_size=max_physical_batch_size,
            optimizer=optimizer,
        ) as new_data_loader:
            weights_before = torch.clone(model._module.fc.weight)
            for i, (x, y) in enumerate(new_data_loader):
                self.assertTrue(x.shape[0] <= max_physical_batch_size)

                out = model(x)
                loss = (y - out).mean()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if len(x) == 0:
                    self.assertTrue(
                        torch.allclose(model._module.fc.weight, weights_before)
                    )
                else:
                    self.assertFalse(
                        torch.allclose(model._module.fc.weight, weights_before)
                    )
                    weights_before = torch.clone(model._module.fc.weight)

    def test_equivalent_to_one_batch(self) -> None:
        torch.manual_seed(1337)
        model, optimizer, data_loader = self._init_training()

        privacy_engine = PrivacyEngine()
        model, optimizer, data_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
            poisson_sampling=False,
            grad_sample_mode=self.GSM_MODE,
        )

        with BatchMemoryManager(
            data_loader=data_loader, max_physical_batch_size=3, optimizer=optimizer
        ) as data_loader:
            for x, y in data_loader:
                out = model(x)
                loss = (y - out).mean()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        memory_manager_weights = model._module.fc.weight.detach()

        torch.manual_seed(1337)
        model, optimizer, data_loader = self._init_training()

        privacy_engine = PrivacyEngine()
        model, optimizer, data_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
            poisson_sampling=False,
            grad_sample_mode=self.GSM_MODE,
        )

        for x, y in data_loader:
            out = model(x)
            loss = (y - out).mean()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        vanilla_weights = model._module.fc.weight.detach()

        self.assertTrue(torch.allclose(memory_manager_weights, vanilla_weights))


class BatchMemoryManagerTestWithExpandedWeights(BatchMemoryManagerTest):
    GSM_MODE = "ew"

    def test_empty_batch(self) -> None:
        pass


class BatchMemoryManagerTestWithFunctorch(BatchMemoryManagerTest):
    GSM_MODE = "functorch"


class BatchMemoryManagerEarlyExitTest(unittest.TestCase):
    def _init_training(self, *, num_workers: int = 0) -> None:
        self.engine = PrivacyEngine()
        model = nn.Linear(4, 1, bias=False)
        self.weight = model.weight
        loader = DataLoader(
            TensorDataset(100 * torch.eye(4)), batch_size=4, num_workers=num_workers
        )
        private = self.engine.make_private(
            module=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            data_loader=loader,
            noise_multiplier=0.0,
            max_grad_norm=1.0,
            loss_reduction="sum",
        )
        assert len(private) == 3
        module, self.optimizer, loader = private
        assert isinstance(module, nn.Module)
        self.model = module
        self.manager = BatchMemoryManager(
            data_loader=loader, max_physical_batch_size=2, optimizer=self.optimizer
        )

    def _step(self, x: torch.Tensor) -> None:
        self.optimizer.zero_grad()
        self.model(x).sum().backward()
        self.optimizer.step()

    def _assert_batch_discarded(self) -> None:
        self.assertEqual(self.optimizer._step_skip_queue, [])
        self.assertFalse(self.optimizer._is_last_step_skipped)
        self.assertIsNone(getattr(self.weight, "summed_grad"))
        self.assertIsNone(getattr(self.weight, "grad_sample"))
        self.assertIsNone(self.weight.grad)

    def test_restart_after_skipped_step(self) -> None:
        self._init_training()
        with self.manager as loader:
            for (x,) in loader:
                self._step(x)
                self.optimizer.zero_grad()
                break

            self.assertEqual(len(self.engine.accountant), 0)
            for (x,) in loader:
                self._step(x)

        # Each coordinate is one sample's contribution to the noisy sum.
        torch.testing.assert_close(self.weight.grad, torch.ones_like(self.weight))
        self.assertEqual(len(self.engine.accountant), 1)

    def test_exit_before_step(self) -> None:
        self._init_training()
        with self.manager as loader:
            for (x,) in loader:
                self.model(x).sum().backward()
                break

        self._assert_batch_discarded()

    def test_distributed_per_layer_exit_before_step(self) -> None:
        model = GradSampleModule(nn.Linear(1, 1, bias=False))
        with patch("torch.distributed.get_rank", return_value=0), patch(
            "torch.distributed.get_world_size", return_value=1
        ):
            optimizer = DistributedPerLayerOptimizer(
                torch.optim.SGD(model.parameters(), lr=0.1),
                noise_multiplier=0.0,
                max_grad_norm=[1.0],
                expected_batch_size=1,
            )
        accountant = PrivacyEngine().accountant
        optimizer.attach_step_hook(accountant.get_optimizer_hook_fn(sample_rate=0.5))
        with BatchMemoryManager(
            data_loader=DataLoader(TensorDataset(torch.ones(2, 1))),
            max_physical_batch_size=1,
            optimizer=optimizer,
        ) as loader:
            for (x,) in loader:
                model(x).mean().backward()
                self.assertEqual(optimizer.accumulated_iterations, 1)
                break

            for (x,) in loader:
                self.assertEqual(optimizer.accumulated_iterations, 0)
                optimizer.zero_grad()
                model(x).mean().backward()
                optimizer.step()
                break

        self.assertEqual(accountant.history, [(0.0, 0.5, 1)])

    def test_exception_after_skipped_step(self) -> None:
        self._init_training()
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.manager as loader:
                for (x,) in loader:
                    self._step(x)
                    raise RuntimeError("interrupted")

        self._assert_batch_discarded()
        self.assertEqual(len(self.engine.accountant), 0)

    def test_exception_after_accounting(self) -> None:
        self._init_training()
        with patch.object(
            self.optimizer.original_optimizer, "step", side_effect=RuntimeError
        ):
            with self.assertRaises(RuntimeError), self.manager as loader:
                for (x,) in loader:
                    self._step(x)

        self.assertEqual(len(self.engine.accountant), 1)
        self._assert_batch_discarded()

    def test_exit_with_prefetch(self) -> None:
        self._init_training(num_workers=1)
        with self.manager as loader:
            for (x,) in loader:
                self._step(x)
                break

        self._assert_batch_discarded()
        with self.manager as loader:
            for (x,) in loader:
                self._step(x)

        torch.testing.assert_close(self.weight.grad, torch.ones_like(self.weight))
        self.assertEqual(len(self.engine.accountant), 1)
