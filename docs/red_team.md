# Red team: how could this challenge be gamed, and what stops it

We attacked our own challenge before opening it. Each line: the attack,
whether it works, and the defence.

| # | Attack | Works? | Defence |
|---|---|---|---|
| 1 | **Look up the test trips in the public DMA archive** (Nov-Dec 2026 is public): match each track to the raw AIS and read where the ship went. | Technically yes: the data is public. | Dates removed (only hours since departure, hour and weekday), ships anonymized with a secret salt, explicit rule (terms 5, cheating = 0 for the course). The **time capsule** re-scores the final submissions on trips sailed *after* submission, which no look-up can know. |
| 2 | **Download the archive at run time** from inside the submission container. | Yes if the workers have internet (Codabench default). | Terms 5; ask the course team to run the queue with `COMPETITION_CONTAINER_NETWORK_DISABLED`; a day of raw data is 600 MB, the run has 1 hour. |
| 3 | **Train on the public test labels**, read from the data folder instead of `fit`'s argument. | Yes: the template ships public labels. | Terms 6; the final ranking is on the private set, whose labels are not in the container (they are in `reference_data`, read only by the scoring program). |
| 4 | **Recompute the anonymous ids** from public IMO numbers. | No. | The salt is an organizer secret (`AIS_SALT`), not in the repository. |
| 5 | **Probe the private set** through the leaderboard. | No. | Private scores are hidden until the end (`hidden: True`, `hide_score_output`), 5 submissions a day. |
| 6 | **Overconfident lottery**: put all mass on one guess, hope to win on the public set. | No. | NLL is strictly proper; a confident miss costs 13.8 nats; public and private are independent sets of ships. |
| 7 | **Degenerate output** (NaN, negative, wrong shape, all zeros). | No. | `check_proba` fails the submission loudly; rows are renormalized, so scale cannot be gamed. |
| 8 | **Memorize ships** (`ship_id` is stable). | Partly, and that is fine. | Allowed and realistic (a port knows its regular callers), but 15 % of ships are held out: the *new ships* column exposes it, and the ship-grouped CV does not reward it. |
| 9 | **Read the future in the inputs** (congestion counting a stop that has not lasted yet, track points after the cut). | No. | Congestion counts only stops older than 45 min at the cut; points are resampled backwards from the cut; unit checks in the starting kit. Residual: a 2-minute bin can hold reports up to 2 minutes after the cut (negligible, documented). |
| 10 | **Exploit the trip definition** (a trip ends at the first stop of 45 min). | No advantage. | The same definition for train and test; stops are clustered on the training period only. |
| 11 | **Exceed the time limit** with a huge model. | Self-defeating. | 1 hour for the whole run; baselines finish in minutes. |
| 12 | **Chain the trips of a ship**: the origin of a ship's next test trip (its `src_class`, the first points of its track) is where its previous trip ended. | **Yes, in our first build**: 63 % of the test trips had their destination among the origins of the same ship's other test trips; boosting those candidates gained 0.25 nats (measured, `exp/chain_leak.py`). | Fixed: **one trip per ship in each test set** (`ONE_TEST_TRIP_PER_SHIP`). Train keeps every trip (its labels are given anyway). For the same reason a trip is never cut twice: a later cut shows the future of an earlier one. |
| 13 | **Read the future or the date in the crew fields**: a destination or ETA typed after the cut, a date typed in the destination, the ETA as a date. | No. | The crew fields are the last broadcast *at or before* the cut (as-of join on the time each value was first seen); digits are removed from the destination; the ETA is given as hours from the cut, never as a date. |

Residual risks accepted: attacks 1-3 rely on the rules, as in every
challenge built on public data; the time capsule is the technical backstop
for attack 1.
