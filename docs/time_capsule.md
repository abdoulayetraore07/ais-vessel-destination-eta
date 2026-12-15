# Time capsule

The test trips (November-December 2026) are public AIS data. To make the
final ranking immune to any look-up, the organizers re-score the final
submissions once more on trips sailed **after** the competition opened.

1. Download and compact the new days (e.g. February-March 2027):
   `AIS_DATA=<new> pipeline/run_days.sh 2027-02-01 2027-03-31 3`, then
   `python pipeline/build_events.py <new>/compact <new>/work`.
2. Rebuild a test set with the competition's ports, exits and classes
   frozen, and the same secret salt:

   ```bash
   export AIS_SALT=... AIS_DATA=<new> AIS_CAPSULE=<competition OUT>
   export AIS_TEST_START=2027-02-01 AIS_DATA_END=2027-04-01
   python pipeline/build_dataset.py <new>/work <new>/capsule
   python pipeline/features.py <new>/work <new>/capsule
   ```

3. `python tools/make_capsule_home.py <competition home> <new>/capsule <capsule home>`
4. For each final submission, run the bundle's ingestion and scoring with
   `BENCHOPT_DATA_HOME=<capsule home>` (see the README), and publish the
   `nll_private` column as the time-capsule table.
