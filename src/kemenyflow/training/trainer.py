"""Flow-matching trainer for the sparse basin-escape model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..models.flow import BasinFlowModel
from ..network import KineticNetwork
from .pairs import EscapePair


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    epochs: int = 3_000
    learning_rate: float = 1e-3
    embedding_dim: int = 64
    hidden_dim: int = 128
    graph_layers: int = 3
    flow_depth: int = 3
    dropout: float = 0.0
    device: str = "cpu"
    random_state: int = 0
    checkpoint_interval: int = 1
    checkpoint_times: tuple[float, ...] = (0.25, 0.5, 0.75)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model: BasinFlowModel
    losses: tuple[float, ...]
    n_pairs: int
    best_loss: float
    best_epoch: int
    checkpoint_losses: tuple[tuple[int, float], ...]
    last_state_dict: dict[str, torch.Tensor]
    last_is_best: bool


def _clone_state_dict(model: BasinFlowModel) -> dict[str, torch.Tensor]:
    """Copy a model state independently of subsequent optimizer updates."""

    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _tensors_equal(first: torch.Tensor, second: torch.Tensor) -> bool:
    if first.layout == torch.strided and second.layout == torch.strided:
        return bool(torch.equal(first, second))
    if first.layout != second.layout:
        return False
    first_sparse = first.coalesce()
    second_sparse = second.coalesce()
    return bool(
        torch.equal(first_sparse.indices(), second_sparse.indices())
        and torch.equal(first_sparse.values(), second_sparse.values())
    )


def _checkpoint_loss(
    model: BasinFlowModel,
    source_onehot: torch.Tensor,
    target_onehot: torch.Tensor,
    checkpoint_times: tuple[float, ...],
) -> float:
    """Evaluate a deterministic full-pair loss for checkpoint selection."""

    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        embedding = model.encode()
        n_pairs, n_states, n_clusters = source_onehot.shape
        repeated_embedding = (
            embedding.unsqueeze(0).expand(n_pairs, -1, -1).reshape(n_pairs * n_states, -1)
        )
        target_velocity = target_onehot - source_onehot
        for time_value in checkpoint_times:
            interpolated = (1.0 - time_value) * source_onehot + time_value * target_onehot
            prediction = model.head(
                repeated_embedding,
                interpolated.reshape(n_pairs * n_states, n_clusters),
                time_value,
            ).reshape(n_pairs, n_states, n_clusters)
            total += float(F.mse_loss(prediction, target_velocity).cpu())
            count += 1
    model.train(was_training)
    return total / count


class BasinEscapeTrainer:
    def __init__(self, config: TrainerConfig | None = None):
        self.config = TrainerConfig() if config is None else config

    def fit(
        self,
        network: KineticNetwork,
        n_clusters: int,
        pairs: list[EscapePair],
    ) -> TrainingResult:
        if not pairs:
            raise ValueError("at least one escape pair is required")
        if self.config.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.config.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")
        if not self.config.checkpoint_times or any(
            not 0.0 <= value <= 1.0 for value in self.config.checkpoint_times
        ):
            raise ValueError("checkpoint_times must contain values between zero and one")
        np_rng = np.random.default_rng(self.config.random_state)
        torch.manual_seed(self.config.random_state)
        model = BasinFlowModel(
            network,
            n_clusters,
            embedding_dim=self.config.embedding_dim,
            hidden_dim=self.config.hidden_dim,
            graph_layers=self.config.graph_layers,
            flow_depth=self.config.flow_depth,
            dropout=self.config.dropout,
            device=self.config.device,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        source_onehot = F.one_hot(
            torch.stack(
                tuple(
                    torch.tensor(
                        pair.source,
                        dtype=torch.long,
                        device=model.device,
                    )
                    for pair in pairs
                )
            ),
            num_classes=n_clusters,
        ).float()
        target_onehot = F.one_hot(
            torch.stack(
                tuple(
                    torch.tensor(
                        pair.target,
                        dtype=torch.long,
                        device=model.device,
                    )
                    for pair in pairs
                )
            ),
            num_classes=n_clusters,
        )
        target_onehot = target_onehot.float()
        losses: list[float] = []
        initial_checkpoint_loss = _checkpoint_loss(
            model,
            source_onehot,
            target_onehot,
            self.config.checkpoint_times,
        )
        checkpoint_losses = [(0, initial_checkpoint_loss)]
        best_loss = initial_checkpoint_loss
        best_epoch = 0
        best_state = _clone_state_dict(model)
        model.train()
        for epoch in range(1, self.config.epochs + 1):
            pair_index = int(np_rng.integers(0, len(pairs)))
            pair_source = source_onehot[pair_index]
            pair_target = target_onehot[pair_index]
            time_value = float(np_rng.random())
            interpolated = (1.0 - time_value) * pair_source + time_value * pair_target
            target_velocity = pair_target - pair_source
            prediction = model.velocity(interpolated, time_value)
            loss = F.mse_loss(prediction, target_velocity)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if epoch % self.config.checkpoint_interval == 0 or epoch == self.config.epochs:
                selection_loss = _checkpoint_loss(
                    model,
                    source_onehot,
                    target_onehot,
                    self.config.checkpoint_times,
                )
                checkpoint_losses.append((epoch, selection_loss))
                if selection_loss < best_loss:
                    best_loss = selection_loss
                    best_epoch = epoch
                    best_state = _clone_state_dict(model)
        last_state = _clone_state_dict(model)
        last_is_best = all(
            _tensors_equal(best_state[name], last_state[name]) for name in best_state
        )
        model.load_state_dict(best_state)
        model.eval()
        return TrainingResult(
            model=model,
            losses=tuple(losses),
            n_pairs=len(pairs),
            best_loss=best_loss,
            best_epoch=best_epoch,
            checkpoint_losses=tuple(checkpoint_losses),
            last_state_dict=last_state,
            last_is_best=last_is_best,
        )
