# `examples/shelves` — one driver for every ice shelf

One chain for all shelves in `registry.py`: the ten of the Amundsen and Bellingshausen Seas, the Beardmore sector and test boxes on the Ross Ice Shelf, the whole Ross in
20 pieces, and Pine Island's melt in tiles (its strips, stack and graph are made in `examples/pig`). Adding a shelf = adding a line to the registry.

```bash
cd /wd2/projects/stereo_melt/examples; PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python

# 1. data, once per shelf or for all of them (what is on disk is skipped)
$PY -m shelves.fetch_strips --shelf getz                      # PGC strips at 16 m, 8 MB each -> data/REMA/strips_16m
$PY -m shelves.fetch_atl06 --sector ase                       # ICESat-2, straight from NASA (Earthdata login in ~/.netrc)
$PY -m shelves.fetch_cryotempo --workers 12; $PY -m shelves.store_cryotempo --sector ase     # CryoSat-2 points
$PY -m shelves.fetch_eolis getz cosgrove ...                  # CryoSat-2 swaths
$PY -m shelves.fetch_airborne --workers 6; $PY -m shelves.fetch_irmcr2      # IceBridge lasers; IceBridge radar thickness (public, no CReSIS login)

# 2. strips to graph and package, two shelves at a time; 3. the melt of each shelf as soon as it is ready
nohup setsid bash shelves/scripts/region_queue.sh getz cosgrove ... > shelves/logs/region_queue.log 2>&1 < /dev/null &
nohup setsid bash shelves/scripts/region_melt.sh  getz cosgrove ... > shelves/logs/region_melt.log  2>&1 < /dev/null &
STAGE=prepare nohup setsid bash shelves/scripts/region_melt.sh ...      # or in two queues: everything before the layer graph (no graphics card), and with STAGE=solve the layer graph of the shelves that are ready
nohup setsid bash shelves/scripts/region_halves.sh getz cosgrove ... > shelves/logs/region_halves.log 2>&1 < /dev/null &

# 4. numbers and figures
$PY -m shelves.melt_report --shelf getz --tag d16_imau        # totals, noise, published maps, unseen heights
$PY -m shelves.melt_error --shelf getz --tag d16_imau         # what velocity, firn, inflow and noise leave open, cell by cell
$PY -m shelves.region_table --report                          # all shelves -> results/region_table.{csv,md}
```

Shelves too big for one stack in memory go through the chain in parts that reach 8 km beyond each cut (`parts.py`: getz_p1 to getz_p4, abbot_p1 to abbot_p3, george_vi_p1 to george_vi_p3, wilkins_p1 and
wilkins_p2, under `<shelf>/parts/`); `parts.py join` makes one map of them. The graph of one part needs up to 120 GB of memory: no more than four big ones side by side.

One shelf by hand: `scripts/shelf_chain.sh SHELF fast|slow`. Logs are in `<shelf>/logs`: `shelf_chain.log`, `chain_d16.log` (one line per stage), `<stage>_d16.log`, `melt_d16.log`.

What the chain does, stage by stage (`scripts/shelf_chain.sh`, `scripts/sector_chain.sh`):

| Stage | Module | What it settles |
|---|---|---|
| strips | `ingest_nocorr --delivered` | strips enter where PGC puts them; no `pc_align`: before ICESat-2 it moves strips away from their place, and with the datums solved in the graph the melt is the same (Pine Island: 50.25 and 50.29 Gt/yr) |
| stack | `build_stack`, `correct_stack` | 250 m, tide, inverse barometer, mean dynamic topography, geoid |
| extent | `build_min_extent_mask` | ice that floated through the whole window; each delivered strip votes for open water after its own offset is out |
| altimetry | `build_altimetry_stack` | ICESat-2, CryoSat-2 points and swaths, ATM, LVIS as epochs |
| radar | `radar_irmcr2` | IceBridge ice thickness; the clock of every flight is checked against the REMA mosaic (23 Oct 2012 runs 13 s off, 19 Nov 2010 2 s) |
| graph | `build_epoch_graph`, `write_graph_verdicts` | one offset and tilt per strip, one offset per pass |
| fields | `static_fields`, `firn_changes`, `graph_resolve` | exact geoid, IMAU's mean firn air and its change in time |
| package | `export_melt_inputs`, `velocity` | velocity: the quarterly Amundsen mosaics for Pine Island, Thwaites and Dotson/Crosson; everywhere else MEaSUREs, smoothed over 0.15 of the distance to the edge (3-12 km) |
| what floats | `tide_mask` (in `region_melt.sh`) | the share of the ocean tide that ICESat-2 sees in the surface, cell by cell; ice that BedMachine calls floating and that does not move with the tide leaves the map (Beardmore 112 km2, Cosgrove 52). Used only where the check itself works: too noisy on Pine Island and Thwaites |
| firn's mean | `firn_radar` (in `region_melt.sh`) | IMAU's air leaves the floating ice 10-60 m thinner than IceBridge's radar measured it. One shift and a smooth field (it varies over about 100 km) fitted to the radar take that out; the parts of a big shelf share their radar. A rougher field, or BedMachine's firn, writes its bumps into the melt of fast ice |
| each year's speed | `speed_years` (in `region_melt.sh`) | the shelves with one velocity map: the map times a factor that varies slowly in space and time, kriged from MEaSUREs' yearly maps (NSIDC-0720) in squares of 10 km. Stange moves 4 % faster than the map in 2010 and 11 % in 2024, Wilkins about 10 %, Getz 1 %. On Dotson and Crosson, against the quarterly mosaics, it misses the velocity by 28 m/yr (typical; the map alone 38). Those mosaics start in December 2015; the yearly maps show the same mean speed for 2010-2015 within 2 % on Pine Island, Thwaites, Dotson and Crosson, so the first mosaic stands for the years before |
| next to the ground | `ground_zone` | the first two ice thicknesses below grounded ice stand above flotation: there the level of the surface is an unknown, and the ice comes in with the thickness of the grounded side (BedMachine moved by the radar) |
| melt | `melt_tiles`, `pick_recipe` | level run on 500 m; the recipe (Pine Island's or Beardmore's) that predicts the unseen heights better; layer transport graph on 250 m in tiles |
| whose melt | `melt_report`, `region_table` | a map reaches 30 km beyond the shelf's outline and holds pieces of its neighbours: totals and comparisons take the cells nearest to the outlines of the shelf's own `features` (MEaSUREs' names) |
| what to trust | `melt_error` | over squares of 2 km: the error left by the velocity (three velocity maps against each other, and the unrest of the stretching calibrated with radar on the Ross; the smaller), by the firn (draws from what the radar leaves open), by the thickness at the grounding line and by the noise (two halves of the data: `melt_tiles halves`, whole shelf on 500 m cells, `scripts/region_halves.sh` for many shelves; the 250 m halves instead, where solved). `settled`: the mean is larger than twice that error. `total_error` in its .json: the error of the shelf's total, with a tenth of the snowfall and the difference between two firn models in time |

Running many solves at once (`melt_tiles.py run`): every solve stays on one CPU socket; the layer solves share the graphics card through 12 places (`--gpu-places`, locks in `shelves/logs/gpu_places`), whose
queue is first come, first served; a tile that crashes is tried up to three more times; what is solved is skipped, so a stopped run is simply started again. `--start-tag TAG` starts from another set's
solutions, `--tiles t0102 ...` solves these alone. The factor of the preconditioner is in single precision, the solve itself in double: the maps are the same.

A change of the mean firn needs no new solve on slow ice: the melt changes by div(u dH) to first order (two tiles of the Ross solved again: apart by .01-.06 m/yr, typical). `firn_radar --wide` is for the Ross,
where the model's air is right far from the grounded margin.

The older route with `pc_align` (`era_chain.sh`, `graph_chain.sh`, `melt_chain.sh`) still works and is not used for the maps.
