"""Pack light-time corrected Sun and Moon vectors from JPL DE440s.

Run once with Skyfield and jplephem. No network calls during viewing.
https://ssd.jpl.nasa.gov/planets/eph_export.html
https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp
"""
import argparse
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np


SOURCE_SHA256 = "c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2"
DEST = Path(__file__).resolve().parents[1]/"native"/"data"/"ephemeris.npz"


def pack(src, dest=DEST):
    from skyfield.api import load, load_file
    from skyfield.framelib import itrs
    if sha256(src.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise ValueError("Expected JPL de440s.bsp from NAIF")
    eph = load_file(str(src))
    ts = load.timescale(builtin=True)
    last = (date(2051,1,1)-date(2000,1,1)).days
    # 6 h sampling, with extra days for a 4-point interpolator at either end.
    d = np.arange(-12,4*(last+3),dtype=np.float64)/4
    out = np.empty((len(d),2,3),dtype="<f4")
    for i in range(0,len(d),4096):
        days = d[i:i+4096]
        # Convert the day first. Accumulating SI hours from J2000 would
        # otherwise place samples several seconds early after leap seconds.
        y,m,a = np.asarray([(date(2000,1,1)+timedelta(days=int(d))).timetuple()[:3]
                            for d in np.floor(days+.5)]).T
        t = ts.utc(y,m,a,((days+.5)%1.)*24.)
        observer = eph["earth"].at(t)
        # Factor the rapid diurnal spin out of the Earth-fixed vectors.
        # The same nominal sidereal angle is put back in celestial._horizontal.
        angle = np.deg2rad((280.460625+360.985647366*days)%360.)
        c,s = np.cos(angle),np.sin(angle)
        for j,key in enumerate(("sun","moon")):
            p = observer.observe(eph[key]).apparent()
            x,y,z = p.frame_xyz(itrs).km/6378.137
            out[i:i+len(days),j] = np.column_stack((x*c-y*s,x*s+y*c,z))
    if not np.isfinite(out).all():
        raise ValueError("Invalid ephemeris")
    np.savez_compressed(dest,v=out)
    print(dest,out.shape,dest.stat().st_size,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    pack(p.parse_args().source)
