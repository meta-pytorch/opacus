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
from unittest import mock

import numpy as np
import torch
from opacus.data_loader import DPDataLoader
from opacus.utils.uniform_sampler import DistributedUniformWithReplacementSampler
from torch.utils.data import TensorDataset


class PoissonSamplingTest(unittest.TestCase):
    def _init_data(self, seed=0):
        generator = torch.Generator()
        generator.manual_seed(seed)

        samplers = []
        dataloaders = []
        torch.distributed.get_world_size = lambda: self.world_size
        for rank in range(self.world_size):
            torch.distributed.get_rank = lambda: rank
            sampler = DistributedUniformWithReplacementSampler(
                total_size=len(self.dataset),
                sample_rate=self.batch_size / len(self.dataset),
                generator=generator,
            )
            dataloader = torch.utils.data.DataLoader(
                self.dataset, batch_sampler=sampler
            )

            samplers.append(sampler)
            dataloaders.append(dataloader)

        return samplers, dataloaders

    def setUp(self) -> None:
        self.world_size = 2
        self.data_size = 100
        self.batch_size = 10
        self.dataset = [
            (torch.randn(10), torch.randn(10)) for _ in range(self.data_size)
        ]

        self.samplers, self.dataloaders = self._init_data(seed=7)

    def test_length(self) -> None:
        for sampler in self.samplers:
            self.assertEqual(len(sampler), 10)
        for dataloader in self.dataloaders:
            self.assertEqual(len(dataloader), 10)

    def test_batch_sizes(self) -> None:
        for dataloader in self.dataloaders:
            batch_sizes = []
            for x, _y in dataloader:
                batch_sizes.append(x.shape[0])

            self.assertGreater(len(set(batch_sizes)), 1)
            self.assertAlmostEqual(
                np.mean(batch_sizes), self.batch_size // self.world_size, delta=2
            )

    def test_separate_batches(self) -> None:
        indices = {
            rank: [i.item() for batch in self.samplers[rank] for i in batch]
            for rank in range(self.world_size)
        }
        for rank1 in range(self.world_size):
            for rank2 in range(rank1 + 1, self.world_size):
                # Separate workers output separate indices
                self.assertEqual(len(set(indices[rank1]) & set(indices[rank2])), 0)

        all_indices = set()
        for rank in range(self.world_size):
            all_indices |= set(indices[rank])

        # Note that with poisson sampling, the proportion of distinct samples seen during one epoch (1 - 1/e)
        # So the number of distinct samples is expected to be strictly less than the number of samples
        self.assertLessEqual(len(all_indices), self.data_size)


class PoissonSamplingEmptyBatchTest(unittest.TestCase):
    """
    With a small expected local batch size, some Poisson draws select no
    sample on a replica. These empty batches have to be emitted like any other
    batch, as the non-distributed sampler does.
    """

    WORLD_SIZE = 2
    DATA_SIZE = 40
    SAMPLE_RATE = 0.05  # expected local batch size is 1

    def setUp(self) -> None:
        self.dataset = TensorDataset(
            torch.randn(self.DATA_SIZE, 4), torch.randint(0, 2, (self.DATA_SIZE,))
        )

    def _as_replica(self, rank):
        # the sampler reads world size and rank once, in its constructor
        return mock.patch.multiple(
            torch.distributed,
            get_world_size=lambda: self.WORLD_SIZE,
            get_rank=lambda: rank,
        )

    def _sampler(self, rank, steps=None):
        generator = torch.Generator().manual_seed(10 + rank)
        with self._as_replica(rank):
            return DistributedUniformWithReplacementSampler(
                total_size=self.DATA_SIZE,
                sample_rate=self.SAMPLE_RATE,
                steps=steps,
                generator=generator,
            )

    def test_empty_batches_are_yielded(self) -> None:
        for rank in range(self.WORLD_SIZE):
            with self.subTest(rank=rank):
                sampler = self._sampler(rank)
                batches = list(sampler)

                self.assertEqual(len(batches), len(sampler))
                # make sure this seed actually produces an empty batch
                self.assertTrue(any(len(batch) == 0 for batch in batches))

    def test_replicas_yield_same_number_of_batches(self) -> None:
        num_batches = {
            len(list(self._sampler(rank))) for rank in range(self.WORLD_SIZE)
        }
        self.assertEqual(num_batches, {int(1 / self.SAMPLE_RATE)})

    def test_mean_batch_size_is_not_biased(self) -> None:
        # dropping empty batches raised the mean of the emitted batches
        # from 1.0 to about 1.56 for these parameters
        steps = 2000
        for rank in range(self.WORLD_SIZE):
            with self.subTest(rank=rank):
                sampler = self._sampler(rank, steps=steps)
                batch_sizes = [len(batch) for batch in sampler]

                self.assertEqual(len(batch_sizes), steps)
                self.assertAlmostEqual(
                    np.mean(batch_sizes),
                    self.SAMPLE_RATE * sampler.num_samples,
                    delta=0.1,
                )

    def test_dpdataloader_keeps_empty_batches(self) -> None:
        for rank in range(self.WORLD_SIZE):
            with self.subTest(rank=rank):
                generator = torch.Generator().manual_seed(10 + rank)
                with self._as_replica(rank):
                    data_loader = DPDataLoader(
                        self.dataset,
                        sample_rate=self.SAMPLE_RATE,
                        distributed=True,
                        generator=generator,
                    )
                batches = list(data_loader)

                self.assertEqual(len(batches), len(data_loader))
                empty_batches = [x for x, _y in batches if x.shape[0] == 0]
                self.assertGreater(len(empty_batches), 0)
                for x in empty_batches:
                    self.assertEqual(x.shape, (0, 4))
