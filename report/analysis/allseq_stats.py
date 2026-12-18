"""Statistics quoted in report.tex (Table 2, retrieval adjacency, failure modes) from run5 + EI-Nexus; run from repo root."""
import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import binomtest, fisher_exact
O=Path("report/analysis/out")
FULL=["00_peanuts_dark","01_peanuts_light","02_rocket_earth_light","03_rocket_earth_dark","06_ziggy_and_fuzz","07_ziggy_and_fuzz_hdr","08_peanuts_running","09_ziggy_flying_pieces","11_all_characters","13_airplane","14_ziggy_in_the_arena"]
r=pd.read_csv(O/"run5_queries.csv"); r=r[r.groundtruth_valid.astype(bool)]
r=pd.DataFrame(dict(sequence=r.sequence,frame=r.frame.astype(int),label=r.method,ok=r.success_0p10m_5deg.astype(bool),pe=r.position_error_m,re=r.rotation_error_deg,inl=r.pnp_inliers,ev=r.event_count,ret=r.localization_returned.astype(bool),rt=r.runtime_seconds))
e=pd.read_csv(O/"einexus_full_queries.csv"); e=e[e.gt_valid.astype(bool)&e.label.str.startswith("EI")]
e=pd.DataFrame(dict(sequence=e.sequence,frame=e.frame.astype(int),label=e.label,ok=e.success_corr.astype(bool),pe=e.pos_err_m,re=e.rot_err_corr,inl=e.pnp_inliers,ev=e.event_count,ret=e.returned.astype(bool),okraw=e.success_raw.astype(bool),rr=e.rot_err_raw))
d=pd.concat([r,e]); d['full']=d.sequence.isin(FULL)
L=['WP1_RGB','WP2_E2VID','WP2_count','WP2_time_surface','EI-Nexus t20ms','EI-Nexus c10ms']
def wil(k,n,z=1.96):
    p=k/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);return 100*(c-h),100*(c+h)
print("AGG")
for l in L:
    g=d[(d.label==l)&d.full]; p=d[(d.label==l)&~d.full]; k=g.ok.sum()
    lo,hi=wil(k,len(g)); fin=g[g.ret]
    print(f"{l:18s} {k}/{len(g)} CI {lo:.0f}-{hi:.0f} partial {p.ok.sum()}/{len(p)} ret {g.ret.sum()} medpos {100*fin.pe.median():.2f} medrot {fin.re.median():.2f} p90rot {fin.re.quantile(.9):.1f} p90pos {100*fin.pe.quantile(.9):.1f} 2cm1deg {((g.pe<=.02)&(g.re<=1)).sum()} 1m10 {((g.pe<=1)&(g.re<=10)).sum()} 5cm2 {((g.pe<=.05)&(g.re<=2)).sum()} 25cm10 {((g.pe<=.25)&(g.re<=10)).sum()}")
# raw vs corr for EI
for l in ['EI-Nexus t20ms','EI-Nexus c10ms']:
    g=d[(d.label==l)&d.full]; print(l,'raw',g.okraw.sum(),'corr',g.ok.sum(),'medrot raw',g.rr.median(),'corr',g.re.median())
# EI runtime
rts=[]
for s in FULL:
  for w in ['t20ms','c10ms']:
    q=pd.read_csv(f"results/wp3_einexus_00_15/primary/{s}/{w}/per_query_results.csv"); rts.append(q.runtime_seconds)
print("EI runtime median",pd.concat(rts).median())
print("run5 runtime", r.groupby('label').rt.median().round(2).to_dict())
# adjacency via EI c10 retrieval
adj={}
for s in sorted(set(d.sequence)):
  for w in ['c10ms','t20ms']:
    for line in open(f"results/wp3_einexus_00_15/primary/{s}/{w}/retrieval_pairs.txt"):
        q,m=line.split(); f=int(q.split('_')[-1].split('.')[0]); mf=int(m.split('_')[-1].split('.')[0])
        adj.setdefault((s,f,w),[]).append(mf)
d['adj']=[min(abs(x-f) for x in adj[(s,f,'c10ms')])<=5 for s,f in zip(d.sequence,d.frame)]
d['adj20']=[min(abs(x-f) for x in adj[(s,f,'t20ms')])<=5 for s,f in zip(d.sequence,d.frame)]
rg=d[d.label=='WP1_RGB']; print("ADJ c10:",rg.adj.sum(),"of",len(rg), " t20:",rg.adj20.sum())
for l in L:
    g=d[d.label==l]; col='adj20' if 't20' in l else 'adj'
    a=g[g[col]]; n=g[~g[col]]
    print(f"{l:18s} adj {a.ok.sum()}/{len(a)}  nonadj {n.ok.sum()}/{len(n)} p={fisher_exact([[a.ok.sum(),len(a)-a.ok.sum()],[n.ok.sum(),len(n)-n.ok.sum()]])[1]:.2g}")
# failures
print("FAIL")
for l in L:
    g=d[(d.label==l)]; f=g[~g.ok & g.ret]; s=g[g.ok]
    both=((f.pe>.1)&(f.re>5)).mean()
    print(f"{l:18s} fails {len(g)-g.ok.sum()} unreturned {(~g.ret).sum()} both {100*both:.0f}% >1m {(f.pe>1).sum()} inl s/f {s.inl.median()} / {f.inl.median()} ev s/f {s.ev.median()} / {f.ev.median()}")
# 05
g=d[(d.sequence=='05_rpg_building')&(d.label=='WP2_count')]; print("05 events c10 median", g.ev.median())
print("other seq c10 events median range", d[(d.label=='WP2_count')&(d.sequence!='05_rpg_building')].groupby('sequence').ev.median().agg(['min','max']).to_dict())
print(d[d.sequence=='05_rpg_building'].groupby('label').ok.sum().to_dict())
# EI below 20k events t20
g=d[d.label=='EI-Nexus t20ms']; lo=g[g.ev<20000]; print("EI t20 <20k:",lo.ok.sum(),"/",len(lo))
# specific queries
for s,f in [('01_peanuts_light',343),('05_rpg_building',537),('01_peanuts_light',514),('01_peanuts_light',1713)]:
    x=d[(d.sequence==s)&(d.frame==f)]
    print(s,f,"adj",x.adj.iloc[0] if len(x) else None, adj.get((s,f,'c10ms'),[])[:3]); print(x[['label','ok','pe','re','ev']].round(3).to_string(index=False))

