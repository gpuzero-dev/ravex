"""Tests for native streaming / stateful DataLoader and IterableDataset support."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

import ravex


class _StatefulLoader(DataLoader):
    """Minimal StatefulDataLoader-shaped subclass overriding __iter__."""

    def __init__(self, data, batch_size=2):
        super().__init__(data, batch_size=batch_size, shuffle=False)
        self._cursor = 0
        self._data = data
        self._bs = batch_size

    def __iter__(self):
        while self._cursor < len(self._data):
            start = self._cursor
            end = min(start + self._bs, len(self._data))
            self._cursor = end
            yield torch.stack(self._data[start:end])

    def state_dict(self):
        return {"cursor": self._cursor}

    def load_state_dict(self, state):
        self._cursor = int(state["cursor"])


class _StatefulIterable(IterableDataset):
    def __init__(self, total=20):
        super().__init__()
        self.total = total
        self.cursor = 0

    def __iter__(self):
        while self.cursor < self.total:
            val = self.cursor
            self.cursor += 1
            yield torch.tensor([float(val)])

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = int(state["cursor"])


def test_stateful_dataloader_resumes_and_unpatches(storage):
    original_iter = _StatefulLoader.__iter__
    data = [torch.tensor([float(i)]) for i in range(20)]
    seen = []

    @ravex.train_loop(backend="torch_save", checkpoint_every=1, histograms_every=0, metrics=False)
    def train(limit):
        model = nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        loader = _StatefulLoader(data, batch_size=2)
        assert _StatefulLoader.__iter__ is not original_iter
        for idx, batch in enumerate(loader):
            seen.append(batch.view(-1).tolist())
            model(batch).sum().backward()
            opt.step()
            opt.zero_grad()
            if idx + 1 >= limit:
                break

    train(3)
    assert _StatefulLoader.__iter__ is original_iter
    train(2)
    assert _StatefulLoader.__iter__ is original_iter
    assert seen == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]


def test_stateful_iterable_dataset_resumes(storage):
    seen = []

    @ravex.train_loop(backend="torch_save", checkpoint_every=1, histograms_every=0, metrics=False)
    def train(limit):
        model = nn.Linear(1, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        ds = _StatefulIterable(total=20)
        loader = DataLoader(ds, batch_size=2)
        for idx, batch in enumerate(loader):
            seen.append(batch.view(-1).tolist())
            model(batch).sum().backward()
            opt.step()
            opt.zero_grad()
            if idx + 1 >= limit:
                break

    train(2)
    train(2)
    assert seen == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
