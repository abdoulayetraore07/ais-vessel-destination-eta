"""Selection check: of the commercial ships moving at the test instants, how many
can become a test sample, and why the others cannot. Also the end-of-window effect."""
import sys, json, numpy as np, polars as pl
from datetime import datetime, timezone
sys.path.insert(0, '/home/user/ais/challenge/pipeline')
from voyages import cluster_places, sector_gates, assign_members, gate_of, build_trips
W = '/home/user/data/work'; ep = lambda d: int(d.replace(tzinfo=timezone.utc).timestamp())
TRAIN_END, TEST_START, DATA_END = ep(datetime(2026, 11, 1)), ep(datetime(2026, 11, 2)), ep(datetime(2026, 12, 12))
ships = pl.read_parquet(f'{W}/ships.parquet'); stops = pl.read_parquet(f'{W}/stops_all.parquet'); exits = pl.read_parquet(f'{W}/exits.parquet')
st = stops.filter(pl.col('mmsi').is_in(ships['mmsi'].implode()))
_, places, pmem = cluster_places(st.filter(pl.col('t1') < TRAIN_END))
gates = sector_gates(exits.filter(pl.col('t') < TRAIN_END))
st = assign_members(st, pmem, 'place', 1.5)
ex = gate_of(exits).with_columns(pl.when(pl.col('gate').is_in(gates['gate'].implode())).then('gate').otherwise(-1).alias('gate'))
allt = build_trips(st, places, ex, min_h=0.0, max_h=1e9).join(ships.select('mmsi', 'imo', 'ship_type', 'length'), on='mmsi')
print('all trips', allt.height, flush=True)
keys = pl.read_parquet(f'{W}/keys_test.parquet'); inst = np.unique(keys['t_cut'].to_numpy())
print('instants', len(inst), flush=True)
# ships moving (sog >= 2 kn) at each instant: nearest ping within 15 min
rows = []
for b in range(32):
    p = (pl.read_parquet(f'{W}/pos_comm/b{b}.parquet', columns=['mmsi', 'ts', 'sog', 'lat', 'lon']).with_columns(pl.col('ts').dt.epoch('s').alias('t'))
         .filter((pl.col('t') >= TEST_START - 3600) & (pl.col('t') < DATA_END + 3600)).sort('mmsi', 't'))
    q = pl.DataFrame({'mmsi': np.repeat(p['mmsi'].unique().to_numpy(), len(inst)), 'tq': np.tile(inst, p['mmsi'].n_unique())}).sort('mmsi', 'tq')
    j = q.join_asof(p.select('mmsi', 't', 'sog'), left_on='tq', right_on='t', by='mmsi', strategy='nearest', tolerance=900).filter(pl.col('sog') >= 2)
    rows.append(j.select('mmsi', 'tq', 'sog'))
fleet = pl.concat(rows).join(ships.select('mmsi', 'imo', 'ship_type', 'length'), on='mmsi')
print('ship-instants moving', fleet.height, flush=True)
# which trip (any) covers each (ship, instant)
tt = allt.select('mmsi', 't_dep', 't_arr', 'dur_h', 'ev_src', 'ev_dst').sort('mmsi', 't_dep')
f = fleet.sort('mmsi', 'tq').join_asof(tt, left_on='tq', right_on='t_dep', by='mmsi', strategy='backward')
f = f.with_columns(pl.when(pl.col('t_arr').is_null() | (pl.col('tq') >= pl.col('t_arr'))).then(pl.lit('no_trip'))
    .when(pl.col('tq') < pl.col('t_dep') + 900).then(pl.lit('within_15min_of_departure'))
    .when(pl.col('dur_h') < 1).then(pl.lit('trip_shorter_1h'))
    .when(pl.col('dur_h') > 168).then(pl.lit('trip_longer_7d'))
    .when(pl.col('t_dep') < TEST_START).then(pl.lit('departed_before_test_start'))
    .when(pl.col('t_arr') >= DATA_END).then(pl.lit('arrives_after_data_end'))
    .when(pl.col('t_dep') >= DATA_END - 168 * 3600).then(pl.lit('departs_in_last_7_days'))
    .otherwise(pl.lit('eligible')).alias('status'))
res = {'ship_instants_moving': f.height, 'status_share': {r['status']: round(r['n'] / f.height, 4) for r in f.group_by('status').agg(pl.len().alias('n')).iter_rows(named=True)}}
# composition: eligible vs all moving
def comp(d):
    return {'n': d.height, 'type': {r['ship_type']: round(r['n'] / d.height, 3) for r in d.group_by('ship_type').agg(pl.len().alias('n')).sort('n', descending=True).head(6).iter_rows(named=True)},
            'sog_mean': round(float(d['sog'].mean()), 2), 'length_median': float(d['length'].median() or 0)}
res['composition_all_moving'] = comp(f); res['composition_eligible'] = comp(f.filter(pl.col('status') == 'eligible'))
# share eligible by week of the instant: end-of-window effect
f = f.with_columns(((pl.col('tq') - TEST_START) // (7 * 86400)).alias('week'))
res['eligible_share_by_week'] = {int(r['week']): [round(r['e'], 3), r['n']] for r in f.group_by('week').agg((pl.col('status') == 'eligible').mean().alias('e'), pl.len().alias('n')).sort('week').iter_rows(named=True)}
# test samples by week: count and median time to arrival
k = keys.with_columns(((pl.col('t_cut') - TEST_START) // (7 * 86400)).alias('week'))
res['test_samples_by_week'] = {int(r['week']): [r['n'], round(r['yh'], 1)] for r in k.group_by('week').agg(pl.len().alias('n'), pl.col('y_hours').median().alias('yh')).sort('week').iter_rows(named=True)}
# no_trip detail: moving ships whose surrounding events do not form a trip
nt = f.filter(pl.col('status') == 'no_trip'); res['composition_no_trip'] = comp(nt)
# previous / next endpoint event around the no-trip instants
ev = pl.concat([st.filter(pl.col('place') >= 0).select('mmsi', pl.col('t0').alias('te'), pl.lit('berth_or_anchor_place').alias('k')),
                st.filter(pl.col('place') < 0).select('mmsi', pl.col('t0').alias('te'), pl.lit('stop_unclustered').alias('k')),
                ex.select('mmsi', pl.col('t').alias('te'), pl.when(pl.col('gate') >= 0).then(pl.concat_str([pl.lit('gate_'), pl.col('kind')])).otherwise(pl.concat_str([pl.lit('nogate_'), pl.col('kind')])).alias('k'))]).sort('mmsi', 'te')
nt = nt.sort('mmsi', 'tq').join_asof(ev.rename({'k': 'next'}), left_on='tq', right_on='te', by='mmsi', strategy='forward').drop('te')
nt = nt.join_asof(ev.rename({'k': 'prev'}), left_on='tq', right_on='te', by='mmsi', strategy='backward')
res['no_trip_next_event'] = {r['next']: round(r['n'] / nt.height, 3) for r in nt.with_columns(pl.col('next').fill_null('none_before_data_end')).group_by('next').agg(pl.len().alias('n')).sort('n', descending=True).iter_rows(named=True)}
res['no_trip_prev_event'] = {r['prev']: round(r['n'] / nt.height, 3) for r in nt.with_columns(pl.col('prev').fill_null('none')).group_by('prev').agg(pl.len().alias('n')).sort('n', descending=True).iter_rows(named=True)}
json.dump(res, open('r5_select.json', 'w'), indent=1); print(json.dumps({k: res[k] for k in ('composition_no_trip', 'no_trip_next_event', 'no_trip_prev_event')}, indent=1))
