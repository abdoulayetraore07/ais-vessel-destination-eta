# Data

**Source.** AIS reports of the [Danish Maritime Authority](http://aisdata.ais.dk/)
(DMA), 1 June to 11 December 2026: about 17 million reports a day, over
Danish waters and their approaches (the Skagerrak, the Kattegat, the Danish
straits and the western Baltic). The data contain data from the Danish
Maritime Authority, used in accordance with the conditions for the use of
Danish public data.

**From reports to ships at sea.** The organizer pipeline (`pipeline/` in the
repository) keeps class A transponders, bins the reports every 2 minutes,
detects stops (speed under 0.5 kn for at least 45 minutes), clusters the
stops of the training period into ports and anchorages, and defines the
exits of the covered area as 12 compass sectors of 30° around a point of
the Kattegat (56° N, 11° E), for a ship last seen more than 110 km from it.
A trip goes from a port or an entry into the area to the next port or exit,
lasts between 1 hour and 7 days, and is made by a cargo ship, a tanker, a
passenger ship, or another ship longer than 60 m. Scheduled ferries would
otherwise make most of the trips: at most 2 trips per ship and week are
kept, drawn at random.

**Where a trip is cut.** The test sets are **calendar snapshots**: at
random instants (about one every 4 hours from 2 November to 4 December
2026), every ship at sea on a trip is a candidate, whenever it departed,
and each ship keeps one of its snapshots at random, so that each ship
appears once (with two, the start of a ship's next trip would tell where
the previous one ended). The instants stop 7 days (the longest trip) before
the end of the data, so that every trip at sea at an instant is complete in
the data: no bias towards short or long trips at the end of the window. As
at sea, long trips are met more often than short ones. Training trips are
cut once, uniformly over the trip, at least 15 minutes after departure.

**What you predict.** Where the ship is 1, 2, 4, 8, 16 and 24 hours after
the cut. Once it has arrived (stopped at a berth, or left the covered area
through an exit) it stays at its arrival point. The true position at a
horizon is interpolated between the two reports around it; when these are
more than 2 hours apart (a radio gap, 3 % of the labels), the label is
flagged and left out of the score.

**Coordinates.** Positions are given in km in a planar frame (`x_km`,
`y_km`: UTM zone 32N, EPSG:25832, minus 500 km east and 6,200 km north),
where distances are within 0.31 % of the true geodesic distance over the
whole area. Forecasts are in the same frame.

**What the crew says.** Every ship also broadcasts a destination and an ETA
typed by its crew. You get both, as last broadcast *before* the cut: the
destination as free text (digits removed: "DKAAR", "AARHUS", "DK AAR",
"FOR ORDERS", "SKAW>GDANSK"...), the ETA as hours from the cut. They are
often right, sometimes stale, sometimes missing or meaningless: deciding
when to believe them is part of the task.

## Files

Each set (`train`, `public`, `private`) is a folder of two tables sharing
the key `sample_id`, given to your code as an `AISData` object.

**`samples`**: one row per ship and cut.

| column | meaning |
|---|---|
| `sample_id` | anonymous trip id |
| `ship_id` | anonymous ship id, the same in every set |
| `ship_type` | Cargo, Tanker, Passenger, Other, Undefined |
| `length`, `width` | metres |
| `draught_dep` | draught at departure (m), when reported |
| `src_class` | where the trip started: a destination id (a port, or the exit through which it entered), or the "elsewhere" id |
| `elapsed_h` | hours since departure, at the cut |
| `hour`, `weekday` | at the cut (UTC, Monday = 0) |
| `n_points` | number of rows in `points` |
| `crew_dest` | destination typed by the crew, last broadcast before the cut (free text, digits removed; may be empty or junk) |
| `crew_eta_h` | crew ETA minus the cut time, hours (negative: an ETA already past; missing when absent or unreadable) |
| `pos_x_{h}h`, `pos_y_{h}h` | **targets** (train and public only), h in 1, 2, 4, 8, 16, 24: position (km) h hours after the cut |
| `pos_ok_{h}h` | False when that position falls in a radio gap of more than 2 h (left out of the score) |
| `y_port`, `y_hours` | next stop and hours left (train and public only): the targets of the optional table, and a strong help for the main task |

**`points`**: the observed track, up to the cut: every 10 minutes over the
last 6 hours, every 30 minutes before (at most 96 points); a time with no
report within 30 minutes is missing.

| column | meaning |
|---|---|
| `dt_h` | hours before the cut (<= 0) |
| `x_km`, `y_km` | position in the planar frame (km) |
| `lat`, `lon` | degrees |
| `sog` | speed over ground, knots |
| `cog`, `heading` | course over ground and heading, degrees |
| `nav` | navigational status: 0 unknown, 1 under way, 2 at anchor, 3 moored, 4 restricted, 5 constrained by draught, 6 not under command, 7 sailing, 8 aground |

**`meta`** (given to `get_model`): `classes` (the 82 destinations:
`class_id`, `kind` berth / gate / other, `name`, `lat`, `lon`, `x_km`,
`y_km`, `n_train`), `places` (the ports and anchorages found in the data),
`time_edges`.

Port names come from the destination most often typed by the crews of the
training trips that ended there (e.g. "DKAAR" for Aarhus); they are a help
for reading, not ground truth.

## Size

| set | samples | ships |
|---|---|---|
| train (June-October 2026) | 38,242 | 5,590 |
| public test (Nov-Dec 2026) | 1,670 | 1,670 |
| private test (Nov-Dec 2026) | 1,610 | 1,610 |
| **all** | **41,522** | **6,661** |

32.7 % of the test samples are by ships absent from the training set.
