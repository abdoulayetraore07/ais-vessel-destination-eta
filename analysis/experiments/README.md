# Design experiments (organizer side)

The scripts behind the design decisions of the challenge (versions 2, 3
and the Sea-Lane task). They
need the organizer data (non-anonymized keys, the compacted AIS archive),
so they are not runnable by participants. Paths are those of the organizer
machine (`/home/user/data`): edit them to rerun.

| Script | Question | Result | Decision |
|---|---|---|---|
| `chain_leak.py` | In the first build (several test trips per ship), does the origin of a ship's other test trips give away its destination? | 63 % of the public test trips had their destination among the origins of the same ship's other test trips; boosting those candidates improved HGB from 2.79 to 2.54 NLL on held-out ships (tuned on the other half). | **Leak, fixed**: one trip per ship in each test set (`pipeline/build_dataset.py`, `ONE_TEST_TRIP_PER_SHIP`). |
| `crew_mix.py` (+ `crew_mix_result.txt`) | Is the crew's typed destination and ETA worth giving as an input? First build data. | A product of the movement model and the crew forecast, weights tuned on the public set, scored on the private one: NLL 2.75 to 2.31, where 1.34 to 0.86, top-1 63 % to 73 %. | **Given as inputs** (`crew_dest`, `crew_eta_h`, last broadcast before the cut). |
| `neighbours.py` + `ablation.py` | Does the traffic around the ship at the cut (ships within 5 and 20 km, stopped, same or opposite course) help? | HGB + crew: -0.006 NLL, 95 % CI [-0.015, +0.003] (paired bootstrap over ships, public + private). | **Not shipped**: no measurable gain. |
| `ecmwf_fetch.py`, `wx_features.py` + `ablation.py` | Does forecast weather help (ECMWF open data IFS 0.25, wind and wave height at the ship, from the last 00z run published before the cut)? | +0.002 NLL, 95 % CI [-0.009, +0.014]. | **Not shipped**: no measurable gain. |

| `review_v2_eval.py` (+ `hgb_variants.py`, `crew_freshness.py`) | Review of v2 by outside reviewers: does the 10-90 % cut give the horizon away? Do the age of the crew's edits or a 1/trips-per-ship weighting help? | Horizon mask: -0.029 (HGB) to -0.21 (crew) NLL. Freshness: -0.006 [-0.014, +0.001]. Weighting: +0.040 [+0.023, +0.059]. | **Cut changed** to calendar snapshots (v3); freshness and weighting not shipped. |
| `congestion_clock.py` | Do the congestion columns date a sample? | Nearest neighbour 0.1 h away in time (random: 250 h); cut time regressed to 3.3 h. | **Congestion dropped** (v3). |
| `reidentify.py` | Can a test sample be found in the public archive? | 290/300 found without ambiguity from the last point; 35/300 with positions rounded to 1 km. | **Official ranking = time capsule** (trips after the close). |
| `review_v3_eval.py` | After the fix: does the horizon bound still hold? | 20 % of the test samples are outside it; the old mask now costs 1.57 nats. | Fixed. |

`audit_v3.json` gathers these numbers for the starting kit.
`ablation_result.json` holds the numbers of the last two rows. Both negative
results are kept on purpose: a challenge should only add an input that
measurably matters, and a participant who wants to try them is welcome to,
within the rules (no external data inside a submission).

ECMWF open data: © ECMWF, CC BY 4.0, fetched from the Google Cloud mirror
`storage.googleapis.com/ecmwf-open-data`.

## Round 5: the Sea-Lane task (positions at +1 to +24 h, 25 scenarios)

Scripts in `round5/`, results in `r5_*.json`. Measured on the v3 data, with
the models of the baselines (B4b is `B4-port-then-track`, B5c is
`B5-sea-lane`), before the final build; the final numbers are in
`starting_kit_assets/organizer_results.json`.

| File | Question | Result | Decision |
|---|---|---|---|
| `r5_proj.json` | Is the local km frame accurate enough for a score in km? | Old local scaling: median 1.1 %, up to 9.6 % distance error. UTM 32N: at most 0.31 % (0.21 % at Bornholm). | **UTM 32N** (EPSG:25832). |
| `r5_main.json`, `ES` | Is the ranking clear, public and private? Energy score, km, public / private. | B0 268 / 269, B1 353 / 364, B2 100 / 100, B3 89 / 90, B4b 79.4 / 78.6, B5c 71.3 / 72.5. | Ranking kept. |
| `r5_main.json`, `B4b_minus_model` | Do two strong models separate? | B4b - B5c: +8.1 km public (z 10.9; 14.1 by day blocks), +6.1 private (z 6.6; 6.9). A 0.9 / 0.1 mix with a no-crew model adds nothing (B5d). | **B5 = B5c**. |
| `r5_main.json`, `rank_on_good_labels` | Do labels interpolated across radio gaps change the ranking? | 2.9 % of the labels are in a gap of more than 2 h; masking gaps of more than 1 h or 2 h leaves the ranking and the B4b - B5 gap unchanged. | **Mask at 2 h** (`pos_ok`). |
| `r5_main.json`, `permutation`, `VS_p05` | Does the score reward coherent trajectories? | Permuting scenarios across horizons worsens the energy score with z 20 to 30, the variogram score with z 18 to 25. | Variogram score shown on the leaderboard. |
| `r5_main.json`, `ES_vs_M`, `seed_noise_M25` | Are 25 scenarios enough? | ES 72.1 at M = 25, 70.0 at M = 100, order kept; 20-seed SD 0.1 to 0.4 km against a gap of 6.8 to 8.7. | **M = 25**. |
| `r5_main.json`, `coverage_central_region_by_h` | Calibration? | Central 80 % region holds the truth 85-91 % of the time (B5 a little too wide). | Coverage shown on the leaderboard. |
| `r5_select.json` | Who is in the test? | 75.4 % of moving ship-instants are eligible; passenger share 12.4 % to 6.7 %; eligible share by week 74-82 %, then 5 % in the last week. | **Fixed**: test instants stop 7 days before the end of the data, any trip at sea is a candidate. |
| `r5_drift.json` | Does the ranking hold over time (fit on June-July)? | Same order every month, August to December; B4b - B5c 9.2 to 9.4 km throughout. Pre-registered weighting rule (`round5/PREREG_weighting.md`): the +16/+24 h share is 0.77 > 0.75, so horizons are scaled by the typical distance travelled (max share 0.18). | **Scale = 21, 38, 68, 116, 172, 199 km** (recomputed on the full training set). |
