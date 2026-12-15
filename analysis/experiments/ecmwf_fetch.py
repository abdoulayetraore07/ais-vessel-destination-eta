"""Fetch ECMWF open-data IFS 0.25 deg forecasts (CC-BY-4.0) for the study box:
00z runs, steps 0-48 h every 12 h, 10u/10v (oper) and swh (wave).
Byte-range GETs using the .index files, cropped to 53-60N 3-16E."""
import json, time, sys, datetime as dt, urllib.request, numpy as np, eccodes
from pathlib import Path
B='https://storage.googleapis.com/ecmwf-open-data'  # Google mirror
OUT=Path('/home/user/data/ecmwf'); OUT.mkdir(exist_ok=True)
STEPS=[0,12,24,36,48]; LAT=(53,60); LON=(3,16)
def get(url,rng=None,tries=12):
    for k in range(tries):
        try:
            req=urllib.request.Request(url,headers={'Range':f'bytes={rng[0]}-{rng[1]}'} if rng else {})
            with urllib.request.urlopen(req,timeout=60) as r: return r.read()
        except Exception as e:
            time.sleep(min(120,5*2**k)); last=e
    raise last
def crop(msg):
    h=eccodes.codes_new_from_message(msg)
    ni,nj=eccodes.codes_get(h,'Ni'),eccodes.codes_get(h,'Nj')
    v=eccodes.codes_get_values(h).reshape(nj,ni); la0=eccodes.codes_get(h,'latitudeOfFirstGridPointInDegrees')
    lo0=eccodes.codes_get(h,'longitudeOfFirstGridPointInDegrees'); eccodes.codes_release(h)
    lats=la0-0.25*np.arange(nj); lons=(lo0+0.25*np.arange(ni)+180)%360-180
    mi=(lats>=LAT[0])&(lats<=LAT[1]); mj=(lons>=LON[0])&(lons<=LON[1])
    sub=v[mi][:,mj]; oj=np.argsort(lons[mj])
    return sub[:,oj].astype(np.float32), lats[mi], np.sort(lons[mj])
d=dt.date.fromisoformat(sys.argv[1]); end=dt.date.fromisoformat(sys.argv[2])
while d<=end:
    f=OUT/f'{d}.npz'
    if not f.exists():
      try:
        ds=d.strftime('%Y%m%d'); arr={}
        for st in STEPS:
            for stream,params in (('oper',('10u','10v')),('wave',('swh',))):
                base=f'{B}/{ds}/00z/ifs/0p25/{stream}/{ds}000000-{st}h-{stream}-fc'
                idx=[json.loads(l) for l in get(base+'.index').decode().splitlines() if l.strip()]
                for p in params:
                    e=[x for x in idx if x.get('param')==p][0]
                    g,la,lo=crop(get(base+'.grib2',(e['_offset'],e['_offset']+e['_length']-1)))
                    arr[f'{p}_{st}']=g
                time.sleep(0.2)
        np.savez_compressed(f,lat=la,lon=lo,**arr); print(d,flush=True)
      except Exception as e:
        print('FAIL',d,e,flush=True)
    d+=dt.timedelta(days=1)
print('done')
