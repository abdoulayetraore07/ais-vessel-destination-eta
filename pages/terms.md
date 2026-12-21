# Terms and Conditions

By participating in this competition you agree to the following.

1. **Submissions must be your own work.** You may use public libraries and
   pretrained models, but the training and modelling code you submit must be
   authored by your team.
2. **No attempt to access the hidden data.** The private test set is used only
   for the final ranking. Any attempt to read, exfiltrate or reverse-engineer
   it is cheating and disqualifies the team.
3. **Fair use of the platform.** Respect the per-day submission limit and the
   execution-time budget. Do not attempt to interfere with other participants'
   runs or the evaluation infrastructure.
4. **Reproducibility.** The organizers may re-run any submission to verify its
   leaderboard score. A submission that cannot be reproduced may be removed.
5. **No external AIS data, no look-up of the trips.** The test trips
   happened in November and December 2026, and AIS data of that period is
   public. Using any AIS data or vessel information other than the
   competition files (the Danish Maritime Authority archive, commercial
   AIS services, port calls, vessel registries...), to train a model or to
   identify a ship or a trip, is cheating. So is any attempt to undo the
   anonymization of ships and dates.
6. **Train only on what `fit` receives.** Your code may learn only from
   the training set passed to `fit`. Reading the competition files
   directly from disk (for instance the public test labels) to train or
   tune on them is cheating.
7. **The official ranking is the time capsule.** Because the test weeks
   are public data, the final ranking is computed after the close by
   re-running the frozen submissions on ships at sea after the competition
   closed. A submission that carries answers or look-up tables of trips or
   positions,
   or that cannot be re-run on new data, is disqualified; the organizers
   read the code of the top entries.
8. **Data.** The data contain data from the Danish Maritime Authority,
   used in accordance with the conditions for the use of Danish public
   data. Any reuse of the competition files must carry this attribution.

<!-- BEGIN DataCamp course section. Delete up to END for a general release. -->
In the DataCamp course, cheating also results in a grade of 0 for the course
and in failing the master.
<!-- END DataCamp course section. -->

The organizers may adjust these rules and will announce any change on the
competition pages.
