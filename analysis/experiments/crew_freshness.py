"""As-of freshness of the crew fields at the cut (organizer data)."""
import polars as pl
W = '/home/user/data/work'
st = (pl.scan_parquet('/home/user/data/compact/static/*.parquet')
      .select('mmsi', 'destination', 'eta', 'first_ts').collect()
      .with_columns(pl.col('first_ts').dt.epoch('s').alias('t'))
      .filter(pl.col('destination').is_not_null()).sort('mmsi', 't'))
st = st.with_columns(
    (pl.col('destination') != pl.col('destination').shift(1).over('mmsi'))
    .fill_null(True).alias('dchg'),
    (pl.col('eta') != pl.col('eta').shift(1).over('mmsi'))
    .fill_null(True).alias('echg'))
st = st.with_columns(
    pl.when('dchg').then('t').otherwise(None).forward_fill().over('mmsi').alias('d_start'),
    pl.when('echg').then('t').otherwise(None).forward_fill().over('mmsi').alias('e_start'),
    pl.col('dchg').cum_sum().over('mmsi').alias('d_nchg'))
out = []
for sp in ('train', 'test'):
    k = pl.read_parquet(f'{W}/keys_{sp}.parquet').select('sample_id', 'mmsi', 't_dep', 't_cut').sort('mmsi', 't_cut')
    j = k.join_asof(st.select('mmsi', 't', 'd_start', 'e_start', 'd_nchg'),
                    left_on='t_cut', right_on='t', by='mmsi', strategy='backward')
    # number of destination changes since departure (as-of)
    j2 = k.join_asof(st.select('mmsi', 't', 'd_nchg').rename({'d_nchg': 'n_dep'}),
                     left_on='t_dep', right_on='t', by='mmsi', strategy='backward')
    j = j.join(j2.select('sample_id', 'n_dep'), on='sample_id')
    out.append(j.select(
        'sample_id',
        ((pl.col('t_cut') - pl.col('d_start')) / 3600).clip(0, 168).alias('dest_age_h'),
        ((pl.col('t_cut') - pl.col('e_start')) / 3600).clip(0, 168).alias('eta_age_h'),
        (pl.col('d_start') > pl.col('t_dep')).cast(pl.Int8).alias('dest_changed'),
        (pl.col('d_nchg') - pl.col('n_dep').fill_null(0)).clip(0, 20).alias('n_dest_chg')))
f = pl.concat(out)
f.write_parquet('/home/user/ais/exp2/fresh.parquet')
print(f.describe())
