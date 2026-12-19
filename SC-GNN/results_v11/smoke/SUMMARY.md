# V11 results

Lower normalized MAE is better. Fresh seeds 52--61; fixed V10 splits.
Incomplete comparisons are not significance claims. See PREREGISTRATION.md.

## cycle3

| Model | n/10 | Mean ± 95% t CI | Params (inactive) | s/epoch | Peak MB | Per-seed test scores |
|---|---|---|---|---|---|---|
| rd | 1 | 0.611437 ± nan | 91265 (0) | 0.034 | 111 | 52: 0.61144 |
| rd_learned | 1 | 0.725121 ± nan | 132870 (0) | 0.098 | 131 | 52: 0.72512 |
| rd_stopgrad | 1 | 0.723819 ± nan | 132870 (41605) | 0.071 | 112 | 52: 0.72382 |
| rd_pair_only | 1 | 0.689374 ± nan | 91265 (192) | 0.028 | 111 | 52: 0.68937 |
| rd_node_only | 1 | 0.573288 ± nan | 91265 (1280) | 0.025 | 97 | 52: 0.57329 |
| rd_local | 1 | 0.726233 ± nan | 132870 (0) | 0.043 | 167 | 52: 0.72623 |
## cycle4

| Model | n/10 | Mean ± 95% t CI | Params (inactive) | s/epoch | Peak MB | Per-seed test scores |
|---|---|---|---|---|---|---|
| rd | 0 | pending | | | | |
| rd_learned | 0 | pending | | | | |
| rd_stopgrad | 0 | pending | | | | |
| rd_pair_only | 0 | pending | | | | |
| rd_node_only | 0 | pending | | | | |
| rd_local | 0 | pending | | | | |
## cycle6

| Model | n/10 | Mean ± 95% t CI | Params (inactive) | s/epoch | Peak MB | Per-seed test scores |
|---|---|---|---|---|---|---|
| rd | 0 | pending | | | | |
| rd_learned | 0 | pending | | | | |
| rd_stopgrad | 0 | pending | | | | |
| rd_pair_only | 0 | pending | | | | |
| rd_node_only | 0 | pending | | | | |
| rd_local | 0 | pending | | | | |
## clique4

| Model | n/10 | Mean ± 95% t CI | Params (inactive) | s/epoch | Peak MB | Per-seed test scores |
|---|---|---|---|---|---|---|
| rd | 0 | pending | | | | |
| rd_learned | 0 | pending | | | | |
| rd_stopgrad | 0 | pending | | | | |
| rd_pair_only | 0 | pending | | | | |
| rd_node_only | 0 | pending | | | | |
| rd_local | 0 | pending | | | | |

## H1

| Task | Comparison | n | Mean difference | Exact p | Holm p |
|---|---|---|---|---|---|
| cycle3 | rd_learned − rd | 1 | 0.11368449582891949 | None | None |
| cycle3 | rd_learned − rd_local | 1 | -0.0011119777873410674 | None | None |
| cycle4 | rd_learned − rd | 0 | None | None | None |
| cycle4 | rd_learned − rd_local | 0 | None | None | None |

## H2

| Task | Comparison | n | Mean difference | Exact p | Holm p |
|---|---|---|---|---|---|
| cycle3 | rd − rd_pair_only | 1 | -0.07793692895921611 | None | None |
| cycle3 | rd − rd_node_only | 1 | 0.03814862784692796 | None | None |
| cycle4 | rd − rd_pair_only | 0 | None | None | None |
| cycle4 | rd − rd_node_only | 0 | None | None | None |
| cycle6 | rd − rd_pair_only | 0 | None | None | None |
| cycle6 | rd − rd_node_only | 0 | None | None | None |
| clique4 | rd − rd_pair_only | 0 | None | None | None |
| clique4 | rd − rd_node_only | 0 | None | None | None |

## H3

| Task | Comparison | n | Mean difference | Exact p | Holm p |
|---|---|---|---|---|---|
| cycle6 | rd_learned − rd | 0 | None | None | None |
| clique4 | rd_learned − rd | 0 | None | None | None |

Completed: 6/240. Missing/unfinished runs are listed in missing.json.
