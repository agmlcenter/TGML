import torch
from torch_geometric.data import Batch, Data
from scgnn.grit_port import GritNet
from scgnn.sparse_grit import SparseGrit, prepare


def molecule(n):
    nodes = torch.arange(n)
    edges = torch.stack((nodes, nodes.roll(1)))
    return Data(x=(nodes % 4)[:, None], edge_index=torch.cat([edges, edges.flip(0)], 1),
                edge_attr=torch.ones(2*n, dtype=torch.long), y=torch.tensor([0.]))


def test_full_matches_original_grit():
    graphs = [molecule(7), molecule(13)]
    reference = GritNet().eval()
    cached = SparseGrit().eval()
    cached.load_state_dict(reference.state_dict())
    with torch.no_grad():
        expected = reference(Batch.from_data_list(graphs))
        actual = cached(Batch.from_data_list([prepare(g, 'full', 100, 14, i) for i,g in enumerate(graphs)]))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_all_masks_keep_bonds_self_and_same_pair_budget():
    graph = molecule(20)
    for pct, count in [(10,3),(25,5),(50,10)]:
        for rule in ['random', 'resistance', 'spd', 'rrwp']:
            data = prepare(graph, rule, pct, 14, 0)
            src, dst = data.edge_index
            assert torch.all(dst.bincount()==count)
            pairs = set(zip(src.tolist(), dst.tolist()))
            assert len(pairs) == 20*count
            assert all((i,i) in pairs for i in range(20))
            assert all(tuple(pair) in pairs for pair in graph.edge_index.T.tolist())
            if pct == 25 and rule == 'resistance':
                assert {s for s,d in pairs if d==0} == {0,1,2,18,19}
