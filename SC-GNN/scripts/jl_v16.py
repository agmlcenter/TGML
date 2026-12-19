"""Fixed JL resistance embeddings via Jacobi-preconditioned CG, CPU float64."""
import time
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
import torch
from scgnn.pair_resistance import exact_resistance, resistance_features
from run_v13 import atomic_torch_save
from run_v15_all import write


def project(a, k, seed):
    n = len(a)
    u,v = np.nonzero(np.triu(a,1))
    # Columns are independent projections, nested across k.
    signs = np.random.default_rng(seed).integers(0,2,(k,len(u))).T * 2. - 1.
    rhs = np.zeros((n,k))
    np.add.at(rhs,u,signs)
    np.add.at(rhs,v,-signs)
    rhs /= np.sqrt(k)
    adj = sparse.csr_matrix(a)
    degree = a.sum(1)
    lap = (sparse.diags(degree)-adj).tocsr()
    inv = 1 / np.maximum(degree[:,None],1)
    def dot(x,y):
        return np.einsum('ij,ij->j',x,y)
    x = np.zeros_like(rhs)
    r = rhs.copy()
    p = r*inv
    rz = dot(r,p)
    limit = dot(rhs,rhs)*1e-12
    for _ in range(4*n+10):
        active = dot(r,r)>limit
        if not active.any():
            break
        ap = lap@p
        alpha = np.divide(rz,dot(p,ap),out=np.zeros(k),where=active)
        x += p*alpha
        r -= ap*alpha
        z = r*inv
        new = dot(r,z)
        p = z + p*np.divide(new,rz,out=np.zeros(k),where=active)
        rz = new
    residual = rhs-lap@x
    if not np.isfinite(x).all() or np.any(dot(residual,residual)>limit*1.01+1e-24):
        raise ArithmeticError('PCG did not converge')
    _, labels = csgraph.connected_components(adj,directed=False)
    for c in np.unique(labels):
        x[labels==c] -= x[labels==c].mean(0)
    return x


def estimate(a, pairs, k, seed):
    x = project(a,k,seed)
    delta = x[pairs[0]]-x[pairs[1]]
    return (delta**2).sum(1), (x**2).sum(1)


def graphs(batch):
    ptr = batch.ptr.cpu().numpy()
    edges = batch.edge_index.cpu().numpy()
    pairs = batch.pair_index.cpu().numpy()
    for lo,hi in zip(ptr,ptr[1:]):
        a = np.zeros((hi-lo,hi-lo))
        e = edges[:,(edges[0]>=lo)&(edges[0]<hi)]-lo
        a[tuple(e)] = 1.
        yield a, pairs[:,(pairs[0]>=lo)&(pairs[0]<hi)]-lo


def encode(task, data, k, cache, out):
    elapsed = 0.
    for j,(split,groups) in enumerate(data.items()):
        for i,b in enumerate(groups):
            if (out/'PAUSE').exists():
                return False
            path = cache/f'{task}-{split}-{i}-jl{k}.pt'
            if not path.exists():
                rs,ds = [],[]
                sec = 0.
                for g,(a,pairs) in enumerate(graphs(b)):
                    start = time.perf_counter()
                    r,d = estimate(a,pairs,k,[16,j,i,g])
                    sec += time.perf_counter()-start
                    rs.append(r)
                    ds.append(d)
                diag = torch.tensor(np.concatenate(ds),dtype=torch.float32)
                features = resistance_features(torch.tensor(np.concatenate(rs),dtype=torch.float32))
                assert features.shape == b.pair_res.shape and len(diag)==b.num_nodes
                atomic_torch_save((features,torch.stack([diag,(diag+.001).log()],1),sec),path)
            features,node,sec = torch.load(path,weights_only=True)
            b.pair_res = features.cuda()
            b.node_res = node.cuda()
            elapsed += sec
            if i%10==0:
                print(task,k,split,i,len(groups),flush=True)
    write(out/f'{task}_jl{k}_prep.json',dict(cpu_seconds=elapsed))
    return True


def profile(load, factory, cache, out):
    from peptide_v15 import model_for
    for task in ('zinc','peptides'):
        dest = out/f'{task}_profile.json'
        if dest.exists():
            continue
        data = load(task)
        timings = []
        errors = {32:[],64:[]}
        for i,b in enumerate(data['train'][:4]):
            if (out/'PAUSE').exists():
                return False
            for g,(a,pairs) in enumerate(graphs(b)):
                t = time.perf_counter()
                spd = csgraph.dijkstra(sparse.csr_matrix(a),unweighted=True,directed=False,limit=2)
                u,v = np.nonzero((spd>0)&(spd<=2))
                t1 = time.perf_counter()
                exact = exact_resistance(a)[0][tuple(pairs)]
                t2 = time.perf_counter()
                assert np.array_equal(np.stack([u,v]),pairs)
                row = [t1-t,t2-t1]
                for k in (32,64):
                    start = time.perf_counter()
                    r,_ = estimate(a,pairs,k,[16,0,i,g])
                    row.append(time.perf_counter()-start)
                    errors[k].append(float(np.mean(abs(r-exact)/exact)))
                timings.append(row)
        from scgnn.pair_resistance import PairGNN
        memory = {}
        for variant in ('rd','rd_learned'):
            torch.manual_seed(42)
            model = (model_for(variant) if task=='peptides' else
                     PairGNN(variant,hidden=128,layers=6,level='graph',atom_types=28,bond_types=3,dropout=.1)).cuda()
            b = data['train'][0]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            loss = (model(b)-b.y).abs().mean()
            forward = torch.cuda.max_memory_allocated()-base
            loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()-base
            memory[variant] = dict(forward_mib=forward/2**20,forward_backward_mib=peak/2**20)
            del loss,model
        write(dest,dict(graphs=len(timings),mean_cpu_seconds=dict(zip(['spd','exact','jl32','jl64'],
               np.mean(timings,axis=0).tolist())),mean_graph_relative_error={k:float(np.mean(v)) for k,v in errors.items()},
               memory=memory,batch_size=b.num_graphs))
        del b,data
    return True
