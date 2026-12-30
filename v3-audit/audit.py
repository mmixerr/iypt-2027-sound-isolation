"""V3, №11. Python 3.9+. Только расчёты и синтетические самотесты.
python audit.py [--v2 PATH] [--save PATH]
python audit.py --cal CAL.csv --raw uncalibrated_tube.csv --save corrected.csv
CAL.csv: one row per f and mic 2,3,4 relative to mic 1. Both ratios
are channel j / channel 1, even after exchanging physical positions.
Time convention exp(+i omega t); phase mismatch must be within +/-90 deg.
"""
import argparse, cmath, csv, math, sys, tempfile, subprocess
from pathlib import Path
from math import pi, log, log10, sin, cos, sqrt, isfinite
ROOT=Path(__file__).resolve().parent
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def save(p,rows):
    with open(p,'x',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerows(rows)
def tau(f):
    # Kim (2012), eq.1. m=8, n=1, b=4 mm, t=50 mm.
    K=2*pi*f*.004/343
    end=(log(8/K)-.57722)/pi
    phase=K*(12.5+2*end)
    a=cos(K*end)**2
    return 4*K*a/(sin(phase)**2/a+.5*K*K*(1+cos(12.5*K)*cos(phase)))
def simpson(fn,lo,hi,n):
    assert n>0 and n%2==0
    return (fn(lo)+fn(hi)+sum((4 if i%2 else 2)*fn(lo+i*(hi-lo)/n) for i in range(1,n)))/(3*n)
def R(t):
    phi=.004/2.215
    return -10*log10((1-phi)*10**(-3.5)+phi*t)
def estimate(a,b):
    # g=Gj/G1. Positive real root for nearly phase-matched channels.
    if not all(isfinite(abs(x)) and abs(x)>0 for x in (a,b)):raise ValueError('bad transfer')
    g=cmath.sqrt(a*b)
    if not isfinite(abs(g)) or g.real<=0:raise ValueError('phase ambiguity')
    return g
def calibrate(rows,cal):
    gains={}
    for d in cal:
        j=int(d['mic']);f=float(d['Hz'])
        if j not in (2,3,4) or (f,j) in gains or not isfinite(f) or f<=0:raise ValueError('frequency/channel')
        a,b=[complex(float(d[p+'_re']),float(d[p+'_im'])) for p in ('normal','swapped')]
        gains[f,j]=estimate(a,b)
    if not rows:raise ValueError('empty tube data')
    for d in rows:
        f=float(d['Hz'])
        for side in 'ab':
            for j in (2,3,4):
                x,y=[f'{side}{j}_{p}_Pa' for p in ('re','im')]
                v=complex(float(d[x]),float(d[y]))/gains[f,j]
                if not isfinite(abs(v)):raise ValueError('bad pressure')
                d[x],d[y]=v.real,v.imag
    return [list(rows[0])]+[list(d.values()) for d in rows]
def samples():
    # Synthetic passive reciprocal object, |r|=.5, |t|=.2
    f=3000;k=2*pi*f/343
    x=[-.15,-.12,.12,.15]
    gain=[1,cmath.rect(1.02,.04),cmath.rect(1.09,-.08),cmath.rect(1.12,-.11)]
    cal=[['Hz','mic','normal_re','normal_im','swapped_re','swapped_im']]
    for j in (2,3,4):
        H=cmath.rect(.6+.2*j,.4*j)
        a,b=gain[j-1]*H,gain[j-1]/H
        cal.append([f,j,a.real,a.imag,b.real,b.imag])
    cols=['sample','pair','Hz','c_m_s','W_m','x1_m','x2_m','x3_m','x4_m']
    row=['SYNTHETIC',1,f,343,.04,*x]
    for side,A,D in [('a',1,0),('b',0,1)]:
        for i,z in enumerate(x):
            p,q=(A,.5j*A+.2*D) if z<0 else (.2*A+.5j*D,D)
            v=gain[i]*(p*cmath.exp(-1j*k*z)+q*cmath.exp(1j*k*z))
            cols.extend([f'{side}{i+1}_{part}_Pa' for part in ('re','im')])
            row.extend([v.real,v.imag])
    return cal,[cols,row]
def test(v2=None):
    rows=[['calculated_quantity','value','unit']]
    def push(k,x,u):
        rows.append([k,format(x,'.12g'),u])
    old=(3150/2**(1/6),3150*2**(1/6))
    new=(1000*10**.45,1000*10**.55)
    for name,(lo,hi) in [('V2',old),('base10',new)]:
        push(name+'_lo',lo,'Hz');push(name+'_hi',hi,'Hz')
        for n in (64,256,1024):
            t=simpson(tau,lo,hi,n)
            push(name+'_R_'+str(n),R(t),'dB')
        push(name+'_tau_slit',t,'1')
        push(name+'_wrong_mean_of_dB',simpson(lambda f:R(tau(f)),lo,hi,1024),'dB')
    assert abs(R(simpson(tau,*old,1024))-17.34981708158)<.00001
    push('p94',20e-6*10**(94/20),'Pa rms')
    push('example_sensitivity_50mV_at94',50/(20e-6*10**(94/20)),'mV/Pa')
    push('Qiu_cutoff_60mm',343/.12,'Hz')
    push('V2_cutoff_40mm',343/.08,'Hz')
    for sign in [1,-1]:
        push('coherent_leak_'+str(sign),-20*log10(abs(.2+sign*.02)),'dB')
    push('incoherent_leak',-10*log10(.2**2+.02**2),'dB')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);cal,raw=samples()
        save(tmp/'cal.csv',cal);save(tmp/'raw.csv',raw)
        # Exercise the actual CSV calibration entry point.
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--cal',str(tmp/'cal.csv'),'--raw',str(tmp/'raw.csv'),'--save',str(tmp/'clean.csv')],check=True)
        recovered=read(tmp/'clean.csv')[0]
        assert abs(float(recovered['a3_re_Pa'])-.2*cos(2*pi*3000*.12/343))<1e-10
        if v2:
            v2=Path(v2).resolve()
            def invoke(mode,inp):
                dest=tmp/(inp+'.out.csv')
                subprocess.run([sys.executable,'-B',str(v2/'measure.py'),mode,str(tmp/inp),str(dest)],check=True)
                return read(dest)[0]
            for inp in ('raw.csv','clean.csv'):
                d=invoke('tube',inp)
                for out in ['TL_LR_dB','TL_RL_dB','relative_mismatch']:
                    push(inp+'_'+out,float(d[out]),'dB' if 'TL' in out else '1')
                assert d['flag']==('ok' if inp=='clean.csv' else 'check')
            assert abs(float(d['TL_LR_dB'])+20*log10(.2))<1e-9
            def plus(l):return 10*log10(10**(l/10)+10**(25/10))
            room=[['sample','pair','position','Hz','condition','L1_dB','bg1_dB','L2_dB','bg2_dB']]
            for state,L1,L2 in [('seal',75,45),('open',73,49)]:
                room.append(['SYNTHETIC',1,1,3150,state,plus(L1),25,plus(L2),25])
            save(tmp/'room.csv',room)
            dr=invoke('room','room.csv')
            assert abs(float(dr['delta_D_dB'])-6)<1e-9
            push('room_delta_D',float(dr['delta_D_dB']),'dB')
            push('room_IL',49-45,'dB')
            band=next(d for d in read(v2/'bands.csv') if [d[k] for k in ('t_mm','b_mm','m','n','midpoints','centre_Hz')]==['50','4','8','1','1024','3150'])
            push('abs_diff_V2_vs_Simpson',abs(float(band['door_R_dB'])-R(simpson(tau,*old,1024))),'dB')
            assert float(rows[-1][1])<1e-5
            sys.path.insert(0,str(v2))
            from model import duct
            for f in (3000,3230):
                push('tube_contrast_'+str(f),duct(f,.25)[0]-duct(f,1.)[0],'dB')
            for b in [.25,1.]:
                push('tube_band_TL_'+str(b),-10*log10(simpson(lambda f:duct(f,b)[1],*new,256)),'dB')
            push('tube_band_contrast',float(rows[-2][1])-float(rows[-1][1]),'dB')
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('v2','save','raw','cal'):p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    if a.cal or a.raw:
        if not (a.cal and a.raw and a.save):p.error('need --cal, --raw and --save')
        save(a.save,calibrate(read(a.raw),read(a.cal)))
    else:
        rows=test(a.v2)
        if a.save:save(a.save,rows)
        else:csv.writer(sys.stdout).writerows(rows)
