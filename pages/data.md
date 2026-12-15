# Data

**Source.** AIS reports of the [Danish Maritime Authority](http://aisdata.ais.dk/)
(DMA), 1 June to 11 December 2026: about 17 million reports a day, over
Danish waters and their approaches (the Skagerrak, the Kattegat, the Danish
straits and the western Baltic). The data contain data from the Danish
Maritime Authority, used in accordance with the conditions for the use of
Danish public data.

**From reports to trips.** The organizer pipeline (`pipeline/` in the
repository) keeps class A transponders, bins the reports every 2 minutes,
detects stops (speed under 0.5 kn for at least 45 minutes), clusters the
stops of the training period into ports and anchorages, and defines the
exits of the covered area as 12 compass sectors of 30° around a point of
the Kattegat (56° N, 11° E), for a ship last seen more than 110 km from it.
A trip goes from a port or an entry into the area to the next port or exit,
lasts between 1 hour and 7 days, and is made by a cargo ship, a tanker, a
passenger ship, or another ship longer than 60 m. Scheduled ferries would
otherwise make most of the trips: at most 2 trips per ship and week are
kept, drawn at random. In the test sets, each ship has a single trip:
with two, the start of a ship's next trip would tell where the previous one
ended. Each trip is cut once, at a random time between 10 % and 90 % of
its duration.

**What the crew says.** Every ship also broadcasts a destination and an ETA
typed by its crew. You get both, as last broadcast *before* the cut: the
destination as free text (digits removed: "DKAAR", "AARHUS", "DK AAR",
"FOR ORDERS", "SKAW>GDANSK"...), the ETA as hours from the cut. They are
often right, sometimes stale, sometimes missing or meaningless: deciding
when to believe them is part of the task.

## Files

Each set (`train`, `public`, `private`) is a folder of three tables sharing
the key `sample_id`, given to your code as an `AISData` object.

**`samples`**: one row per trip.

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
| `y_port`, `y_hours` | **targets** (train and public only): next stop and hours left |

**`points`**: the observed track, up to the cut: every 10 minutes over the
last 6 hours, every 30 minutes before (at most 96 points); a time with no
report within 30 minutes is missing.

| column | meaning |
|---|---|
| `dt_h` | hours before the cut (<= 0) |
| `lat`, `lon` | degrees |
| `sog` | speed over ground, knots |
| `cog`, `heading` | course over ground and heading, degrees |
| `nav` | navigational status: 0 unknown, 1 under way, 2 at anchor, 3 moored, 4 restricted, 5 constrained by draught, 6 not under command, 7 sailing, 8 aground |

**`congestion`**: at the cut, the number of ships of any kind that had been
stopped for at least 45 minutes at each port and anchorage
(`place_<id>` columns, see `meta["places"]`).

**`meta`** (given to `get_model`): `classes` (the K destinations: `class_id`,
`kind` berth / gate / other, `name`, `lat`, `lon`, `n_train`), `places`,
`time_edges`.

Port names come from the destination most often typed by the crews of the
training trips that ended there (e.g. "DKAAR" for Aarhus); they are a help
for reading, not ground truth.

## Size

| set | trips | ships |
|---|---|---|
| train (June-October 2026) | 38,240 | 5,589 |
| public test (Nov-Dec 2026) | 1,681 | 1,681 |
| private test (Nov-Dec 2026) | 1,629 | 1,629 |
| **all** | **41,550** | **6,676** |
