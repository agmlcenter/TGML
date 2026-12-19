"""CPU checks for projected features, including isolated nodes and disconnected graphs."""
from run_v16_all import CACHE, torch, ROOT
from jl_v16 import graphs, estimate, exact_resistance, np

a = np.zeros((6,6))
a[0,1] = a[1,0] = a[2,3] = a[3,2] = 1.
r,d = estimate(a,np.array([[0,2],[1,3]]),32,42)
assert np.allclose(r,1.) and np.allclose(d,[.25,.25,.25,.25,0,0])
for path in [CACHE/'zinc.pt', ROOT/'data/LRGB/peptides-struct/pairs-v15/packed/train-00000.pt']:
    obj = torch.load(path, weights_only=False)
    batch = obj['train'][0] if isinstance(obj,dict) else obj[0]
    for k in (32,64):
        predicted, reference = [], []
        for g,(a,pairs) in enumerate(graphs(batch)):
            r,d = estimate(a,pairs,k,[16,0,0,g])
            predicted.extend(r)
            reference.extend(exact_resistance(a)[0][tuple(pairs)])
        assert np.allclose(reference,batch.pair_res[:,0].numpy(),atol=1e-5)
        error = np.mean(abs(np.array(predicted)-reference)/np.array(reference))
        assert error < .15
        print(path.name,k,'mean relative error',error,flush=True)
print('V16 CPU checks passed')
