"""Descriptive conductance diagnostics and matched before/after illustrations."""
import json
import numpy as np
import networkx as nx
import torch
from run_v16_all import ROOT, load, fit, write, PairGNN, Batch
from scgnn.count_data import load_counting
from scgnn.pair_resistance_v11 import paired_model

TASKS = ('cycle3','cycle4','cycle6','clique4')


def zinc_model(_):
    return PairGNN('rd_learned', hidden=128, layers=6, level='graph',
                   atom_types=28, bond_types=3, dropout=.1)


def inspect_batch(model, batch, target, sample=False):
    model.eval()
    model.zero_grad(set_to_none=True)
    records, hooks = [], []
    def capture(layer, args, output):
        h,b = args
        u,v = b.edge_index
        edges = b.edge_index[:,u<v]
        # Capture the actual conductance output from the nested network.
        records[-1].update(edges=edges, resistance=output[:,0].detach(), clip=layer.log_clip)
    def logits(layer, args, output):
        output.retain_grad()
        records.append(dict(logit=output))
    for layer in model.learned:
        hooks.extend([layer.conductance.register_forward_hook(logits),layer.register_forward_hook(capture)])
    try:
        loss = (model(batch)-target).abs().mean()
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    result = []
    for i,rec in enumerate(records):
        logit = rec['logit']
        scale = rec['clip']
        w = (scale*(logit.detach()/scale).tanh()).exp().flatten()
        grad = logit.grad.flatten()
        if not (grad.isfinite().all() and w.isfinite().all() and rec['resistance'].isfinite().all()):
            raise ValueError('Non-finite diagnostic')
        row = dict(layer=i+1, gradient_l2=float(grad.norm()), gradient_rms=float(grad.square().mean().sqrt()),
                   w_quantiles=np.quantile(w.numpy(),[0,.05,.5,.95,1]).tolist(),
                   median_pair_R=float(rec['resistance'].median()))
        if sample:
            resistance = dict(zip(map(tuple,batch.pair_index.t().tolist()),rec['resistance'].tolist()))
            row['edges'] = [[u,v,weight,resistance[u,v]] for (u,v),weight in
                            zip(rec['edges'].t().tolist(),w.tolist())]
        result.append(row)
    return dict(mae=loss.item(),layers=result)


def example(model,state,graphs,mean=0.,std=1.):
    for i,g in enumerate(graphs):
        graph = nx.Graph(g.edge_index.t().tolist())
        if nx.is_connected(graph) and nx.cycle_basis(graph) and list(nx.bridges(graph)):
            break
    else:
        raise ValueError('No connected cycle and bridge example')
    b = Batch.from_data_list([g])
    target = (b.y-mean)/std
    before = inspect_batch(model,b,target,True)
    model.load_state_dict(state)
    return dict(validation_index=i,before=before,after=inspect_batch(model,b,target,True))


def figure(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig,axes = plt.subplots(2,4,figsize=(15,7),layout='constrained')
    for row,(name,label) in enumerate([('cycle4','I2-GNN'),('zinc','ZINC')]):
        sample = json.loads((out/f'{name}_example.json').read_text())
        states = [sample[key]['layers'][-1]['edges'] for key in ('before','after')]
        edges = [(e[0],e[1]) for e in states[0]]
        graph = nx.Graph(edges)
        pos = nx.kamada_kawai_layout(graph)
        for j,(symbol,cmap) in enumerate([('Conductance w','viridis'),('Resistance R','plasma')]):
            vals = np.array([[e[2+j] for e in state] for state in states])
            norm = LogNorm(vmin=min(.95,vals.min()),vmax=max(1.05,vals.max()))
            palette = plt.get_cmap(cmap)
            for k,stage in enumerate(('Initial','Trained')):
                ax = axes[row,2*j+k]
                nx.draw_networkx_edges(graph,pos,edgelist=edges,edge_color=palette(norm(vals[k])),
                                       width=1.5+4*norm(vals[k]),ax=ax)
                nx.draw_networkx_nodes(graph,pos,node_color='#193249',edgecolors='white',node_size=68,ax=ax)
                ax.set_title(f'{label}  ·  {stage}\n{symbol}')
                ax.set_aspect('equal')
                ax.axis('off')
            fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=palette),ax=axes[row,2*j:2*j+2],
                         location='bottom',shrink=.75,aspect=35)
    for ext in ('pdf','png'):
        fig.savefig(out/f'figure1.{ext}',dpi=350)
    plt.close(fig)


def run(out,status):
    torch.set_num_threads(1)
    def paused():
        return (out/'PAUSE').exists() or (ROOT/'results_v16/PAUSE').exists()
    lines = ['# V17 conductance diagnostics','','Mean over ten saved V11 seeds on the first 32 validation graphs. Gradients are with respect to pre-clipping conductance logits under normalized MAE.','','|Task|Layer|Gradient L2|Gradient RMS|Median conductance|','|---|---:|---:|---:|---:|']
    for task in TASKS:
        if paused():
            return False
        parts,mean,std = load_counting(task,ROOT/'data/count_v10',max_train=256)
        batch = Batch.from_data_list(parts[1][:32])
        rows = []
        for seed in range(52,62):
            if paused():
                return False
            dest = out/'diagnostics'/f'{task}_{seed}.json'
            if not dest.exists():
                status('running',f'{task} seed {seed}')
                ck = torch.load(ROOT/f'results_v11/checkpoints/{task}/rd_learned_{seed}.pt',
                                map_location='cpu',weights_only=False)
                model = paired_model('rd_learned',seed,hidden=64,layers=5,bond_types=1)
                if task=='cycle4' and seed==52:
                    write(out/'cycle4_example.json',example(model,ck['best_state'],parts[1],mean,std))
                model.load_state_dict(ck['best_state'])
                row = inspect_batch(model,batch,(batch.y-mean)/std)
                write(dest,dict(task=task,seed=seed,epoch=ck['best_epoch'],**row))
            rows.append(json.loads(dest.read_text())['layers'])
        for i,layer in enumerate(zip(*rows)):
            values = np.mean([[r['gradient_l2'],r['gradient_rms'],r['w_quantiles'][2]] for r in layer],axis=0)
            lines.append(f'|{task}|{i+1}|{values[0]:.5g}|{values[1]:.5g}|{values[2]:.5g}|')
    if paused():
        return False
    status('running','ZINC learned RD seed 42')
    if not (out/'runs/zinc_learned_42.json').exists():
        if not fit(out,load('zinc'),'zinc_learned',42,False,False,factory=zinc_model,dataset_sha=None):
            return False
    if paused():
        return False
    status('running','Figure 1')
    ck = torch.load(out/'checkpoints/zinc_learned_42.pt',map_location='cpu',weights_only=False)
    val = torch.load(ROOT/'data/v16/zinc.pt',map_location='cpu',weights_only=False)['val'][0]
    torch.manual_seed(42)
    write(out/'zinc_example.json',example(zinc_model(None),ck['weights'],val.to_data_list()))
    figure(out)
    lines.extend(['','Figure 1 shows final-layer edges on the first connected validation example with both a cycle and a bridge in each sample. Width and color use a shared log scale for each before/after pair. The ZINC fit is illustrative. Gradient magnitudes alone cannot establish optimization instability.'])
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return True
