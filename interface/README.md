# D3 interface

Owner: Nhan. See `docs/DATA_CONTRACT.md` for the data format and `.claude/agents/d3-builder.md` for the rules.

`data/fixture/` holds real classic-model grids for development: spirals (medium), clean, seed 0, all seven models at n = 10, 30, 60 and 200.

`explorer/` is the multi-page explorer (overview, synthetic, real data). It reads surfaces from `data/seed0` and
two summary files in `explorer/data/`, rebuilt with `python scripts/export_explorer.py`.

Serve locally with `python3 -m http.server -d interface 8000`: the boundary explorer is at `/`, the multi-page
explorer at `/explorer/`.
