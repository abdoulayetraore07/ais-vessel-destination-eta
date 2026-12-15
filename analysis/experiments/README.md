# Design experiments (organizer side)

The scripts behind the design decisions of version 2 of the challenge. They
need the organizer data (non-anonymized keys, the compacted AIS archive),
so they are not runnable by participants. Paths are those of the organizer
machine (`/home/user/data`): edit them to rerun.

| Script | Question | Result | Decision |
|---|---|---|---|
| `chain_leak.py` | In the first build (several test trips per ship), does the origin of a ship's other test trips give away its destination? | 63 % of the public test trips had their destination among the origins of the same ship's other test trips; boosting those candidates improved HGB from 2.79 to 2.54 NLL on held-out ships (tuned on the other half). | **Leak, fixed**: one trip per ship in each test set (`pipeline/build_dataset.py`, `ONE_TEST_TRIP_PER_SHIP`). |
| `crew_mix.py` (+ `crew_mix_result.txt`) | Is the crew's typed destination and ETA worth giving as an input? First build data. | A product of the movement model and the crew forecast, weights tuned on the public set, scored on the private one: NLL 2.75 to 2.31, where 1.34 to 0.86, top-1 63 % to 73 %. | **Given as inputs** (`crew_dest`, `crew_eta_h`, last broadcast before the cut). |
| `neighbours.py` + `ablation.py` | Does the traffic around the ship at the cut (ships within 5 and 20 km, stopped, same or opposite course) help? | HGB + crew: -0.006 NLL, 95 % CI [-0.015, +0.003] (paired bootstrap over ships, public + private). | **Not shipped**: no measurable gain. |
| `ecmwf_fetch.py`, `wx_features.py` + `ablation.py` | Does forecast weather help (ECMWF open data IFS 0.25, wind and wave height at the ship, from the last 00z run published before the cut)? | +0.002 NLL, 95 % CI [-0.009, +0.014]. | **Not shipped**: no measurable gain. |

`ablation_result.json` holds the numbers of the last two rows. Both negative
results are kept on purpose: a challenge should only add an input that
measurably matters, and a participant who wants to try them is welcome to,
within the rules (no external data inside a submission).

ECMWF open data: © ECMWF, CC BY 4.0, fetched from the Google Cloud mirror
`storage.googleapis.com/ecmwf-open-data`.
