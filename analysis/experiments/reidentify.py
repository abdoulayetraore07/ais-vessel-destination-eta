"""Re-identification: match the last test ping to the public archive (Nov-Dec)."""
import os, numpy as np, polars as pl
rng = np.random.default_rng(1)
pts = pl.read_parquet('/home/user/data/challenge/test/points.parquet')
last = pts.sort('dt_h').group_by('sample_id').last()
keys = pl.read_parquet('/home/user/data/work/keys_test.parquet').select('sample_id', 'mmsi')
last = last.join(keys, on='sample_id')
last = last.sample(300, seed=1)
q = last.select('sample_id', 'mmsi', (pl.col('lat').cast(pl.Float64)*1e4).round().cast(pl.Int64).alias('la'), (pl.col('lon').cast(pl.Float64)*1e4).round().cast(pl.Int64).alias('lo'),
                (pl.col('sog').cast(pl.Float64)*10).round().cast(pl.Int64).alias('sg'))
hits = []
days = [f for f in sorted(os.listdir('/home/user/data/compact/pos')) if f >= '2026-11-01']
for f in days:
    d = (pl.scan_parquet('/home/user/data/compact/pos/' + f)
         .select('mmsi', (pl.col('lat').cast(pl.Float64)*1e4).round().cast(pl.Int64).alias('la'), (pl.col('lon').cast(pl.Float64)*1e4).round().cast(pl.Int64).alias('lo'),
                 (pl.col('sog').cast(pl.Float64)*10).round().cast(pl.Int64).alias('sg')).collect())
    hits.append(q.join(d, on=['la', 'lo', 'sg'], how='inner', suffix='_m'))
h = pl.concat(hits)
g = h.group_by('sample_id').agg(pl.col('mmsi').first().alias('true'), pl.col('mmsi_m').unique().alias('cand'))
g = g.with_columns(pl.col('cand').list.len().alias('nc'), pl.col('cand').list.contains(pl.col('true')).alias('ok'))
print('samples', q.height, '| with >=1 match', g.height,
      '| unique candidate & correct', g.filter((pl.col('nc') == 1) & pl.col('ok')).height,
      '| true ship among candidates', g.filter(pl.col('ok')).height)
print(g['nc'].describe())
