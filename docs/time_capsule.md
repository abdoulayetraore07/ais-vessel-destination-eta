# Time capsule

The test trips (November-December 2026) are public AIS data, and a past
trip can be looked up: the last input point of a test sample identifies the
ship in the public archive in 290 of 300 cases (measured,
`analysis/experiments/reidentify.py`, `audit_v3.json`). The **official
ranking** is therefore computed after the close, on trips sailed **after**
the competition closed (April 2027), which no archive held when the code
was submitted.

1. Download and compact the new days (April 2027, plus a margin of 7 days
   so that the last trips can arrive):
   `AIS_DATA=<new> pipeline/run_days.sh 2027-04-01 2027-05-07 3`, then
   `python pipeline/build_events.py <new>/compact <new>/work`.
2. Rebuild a test set with the competition's ports, exits and classes
   frozen, and the same secret salt:

   ```bash
   export AIS_SALT=... AIS_DATA=<new> AIS_CAPSULE=<competition OUT>
   export AIS_TEST_START=2027-04-01 AIS_DATA_END=2027-05-08
   python pipeline/build_dataset.py <new>/work <new>/capsule
   python pipeline/features.py <new>/work <new>/capsule
   ```

3. `python tools/make_capsule_home.py <competition home> <new>/capsule <capsule home>`
4. For each final submission, run the bundle's ingestion and scoring with
   `BENCHOPT_DATA_HOME=<capsule home>` (see the README), and publish the
   `nll_private` column as the official ranking. The capsule is built with
   the same calendar snapshots (one sample per ship), so its scores are on
   the same scale as the leaderboard's.
