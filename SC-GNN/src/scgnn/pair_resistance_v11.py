"""Isolated V11 ablations; V10 model and results remain unchanged."""
import torch
from torch import nn
from torch_geometric.nn import global_add_pool
from .pair_resistance import PairGNN, resistance_features

MODES = ('rd', 'rd_learned', 'rd_stopgrad', 'rd_pair_only', 'rd_node_only', 'rd_local')


def paired_model(mode, seed, **kwargs):
    """Same shared weights and post-initialization RNG across all ablations."""
    torch.manual_seed(seed)
    model = PairGNNV11(mode, **kwargs)
    torch.manual_seed(seed)
    reference = PairGNN('rd', **kwargs)
    model.load_state_dict(reference.state_dict(), strict=False)
    return model


class PairGNNV11(PairGNN):
    def __init__(self, mode, **kwargs):
        if mode not in MODES:
            raise ValueError(mode)
        super().__init__('rd_learned' if mode in ('rd_learned', 'rd_stopgrad', 'rd_local') else 'rd', **kwargs)
        self.variant = mode

    def forward(self, batch):
        h = self.degree(batch.degree)
        if self.atom is not None:
            h = h + self.atom(batch.x)
        if self.variant != 'rd_pair_only':
            h = h + self.node_res(batch.node_res)
        base = self.bond(batch.pair_bond) + self.spd(batch.pair_spd)
        states = [h]
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            features = batch.pair_res
            if self.variant == 'rd_learned':
                features = self.learned[i](h, batch)
            elif self.variant == 'rd_stopgrad':
                features = self.learned[i](h, batch).detach()
            elif self.variant == 'rd_local':
                # Same trainable MLP/parameter count as learned RD, but only
                # endpoints and cached R enter the learned correction; no solve.
                u, v = batch.pair_index
                logit = self.learned[i].conductance(torch.cat((h[u] + h[v], (h[u] - h[v]).abs()), -1)).squeeze(-1)
                scale = torch.exp(8.0 * torch.tanh(logit / 8.0))
                features = resistance_features(batch.pair_res[:, 0] / scale)
            attr = base if self.variant == 'rd_node_only' else base + self.res[i](features)
            h = h + torch.relu(norm(conv(h, batch.pair_index, attr)))
            h = nn.functional.dropout(h, self.dropout, self.training)
            states.append(h)
        if self.level == 'node':
            return self.head(torch.cat(states, -1)).squeeze(-1)
        return self.head(getattr(self, 'pool', global_add_pool)(h, batch.batch)).squeeze(-1)
