import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader
from scgnn.pair_resistance import build_pair_graph
from scgnn.real_v12 import MODES, add_rwse, build, make


def graph():
    a=np.array([[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,1,0]])
    return add_rwse(build_pair_graph(a,torch.tensor([1.]),x=torch.tensor([0,1,2,3]),bond=a))


def test_v12_rwse_cycle():
    g=graph()
    assert torch.allclose(g.rwse[:,0],torch.zeros(4))
    assert torch.allclose(g.rwse[:,1],torch.full((4,),.5))
    assert torch.allclose(g.rwse[:,2],torch.zeros(4))


@pytest.mark.parametrize('mode',MODES)
def test_v12_budget_and_finite_gradient(mode):
    m=build(mode,62)
    count=sum(p.numel() for p in m.parameters())
    assert 450000 <= count <= 500000
    batch=next(iter(DataLoader([graph(),graph()],batch_size=2)))
    out=m(batch)
    assert out.shape==(2,) and torch.isfinite(out).all()
    out.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_v12_spd_control_cannot_read_resistance():
    batch=next(iter(DataLoader([graph()],batch_size=1)))
    original=batch.pair_res.clone()
    m=make('spd_local',16).eval()
    first=m(batch)
    assert torch.equal(original,batch.pair_res)
    batch.pair_res=torch.randn_like(batch.pair_res)*100
    batch.node_res=torch.randn_like(batch.node_res)*100
    assert torch.equal(first,m(batch))


def test_v12_hybrid_capacity_exactly_matched():
    a,b=build('rd_local',62),build('spd_local',62)
    assert sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())


@pytest.mark.parametrize('mode',MODES)
def test_v12_batch_independence(mode):
    m=make(mode,16).eval()
    g=graph();second=graph();second.x[:]=4
    one=next(iter(DataLoader([g],batch_size=1)))
    two=next(iter(DataLoader([g,second],batch_size=2)))
    assert torch.allclose(m(one)[0],m(two)[0],atol=1e-5)
