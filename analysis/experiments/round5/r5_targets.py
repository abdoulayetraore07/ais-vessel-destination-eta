"""Sea-Lane targets with label quality: position at min(t_cut+h, t_arr),
interpolated between the pings around it. Adds gap_s (seconds between the two
pings that frame the label), frozen (h past arrival) and lat/lon."""
import polars as pl, numpy as np
W = '/home/user/data/work'; NB = 32; HS = [1, 2, 4, 8, 16, 24]
def km(lat, lon): return (lon - 10.5) * 111.32 * np.cos(np.radians(56)), (lat - 56.0) * 110.57
for split in ('train', 'test'):
    k = pl.read_parquet(f'{W}/keys_{split}.parquet').select('sample_id', 'mmsi', 't_cut', 't_arr')
    q = pl.concat([k.with_columns(pl.lit(hh).alias('h'), pl.min_horizontal(pl.col('t_cut') + hh * 3600, pl.col('t_arr')).alias('tq'),
                                  (pl.col('t_cut') + hh * 3600 >= pl.col('t_arr')).alias('frozen')) for hh in [0] + HS])
    out = []
    for b in range(NB):
        qq = q.filter(pl.col('mmsi') % NB == b)
        if qq.height == 0: continue
        p = (pl.read_parquet(f'{W}/pos_comm/b{b}.parquet', columns=['mmsi', 'ts', 'lat', 'lon'])
             .with_columns(pl.col('ts').dt.epoch('s').alias('t')).select('mmsi', 't', 'lat', 'lon').sort('mmsi', 't'))
        qq = qq.sort('mmsi', 'tq')
        bw = qq.join_asof(p.rename({'t': 'tb', 'lat': 'la0', 'lon': 'lo0'}), left_on='tq', right_on='tb', by='mmsi', strategy='backward')
        fw = qq.join_asof(p.rename({'t': 'tf', 'lat': 'la1', 'lon': 'lo1'}), left_on='tq', right_on='tf', by='mmsi', strategy='forward')
        out.append(bw.join(fw.select('sample_id', 'h', 'tf', 'la1', 'lo1'), on=['sample_id', 'h']))
    j = pl.concat(out).with_columns(
        pl.when(pl.col('tf').is_null() | (pl.col('tf') == pl.col('tb'))).then(0.0)
        .otherwise((pl.col('tq') - pl.col('tb')) / (pl.col('tf') - pl.col('tb'))).alias('a'))
    j = j.with_columns(
        pl.when(pl.col('h') == 0).then(pl.col('la0')).otherwise(pl.col('la0') + pl.col('a') * (pl.col('la1').fill_null(pl.col('la0')) - pl.col('la0'))).alias('lat'),
        pl.when(pl.col('h') == 0).then(pl.col('lo0')).otherwise(pl.col('lo0') + pl.col('a') * (pl.col('lo1').fill_null(pl.col('lo0')) - pl.col('lo0'))).alias('lon'),
        pl.when(pl.col('h') == 0).then(0).otherwise(pl.col('tf').fill_null(pl.col('tb')) - pl.col('tb')).alias('gap_s'),
        (pl.col('tq') - pl.col('tb')).alias('since_s'))
    x, y = km(j['lat'].to_numpy(), j['lon'].to_numpy())
    j = j.with_columns(pl.Series('x', x), pl.Series('y', y)).select('sample_id', 'h', 'x', 'y', 'lat', 'lon', 'gap_s', 'since_s', 'frozen', 'tq', 't_cut')
    j.write_parquet(f'/home/user/ais/exp5/t5_{split}.parquet')
    jj = j.filter(pl.col('h') > 0)
    print(split, j.height, 'gap>1h', round(float((jj['gap_s'] > 3600).mean()), 4), flush=True)
# consistency with the round-4 targets
a = pl.read_parquet('/home/user/ais/exp4/sl_targets_test.parquet'); b = pl.read_parquet('t5_test.parquet')
m = a.join(b, on=['sample_id', 'h']); print('max |dx| vs round 4:', float((m['x'] - m['x_right']).abs().max()))
