"""Validate Candidate B datasets (3 seeds). Usage: python validate_B.py <data_dir> <scripts_dir_with_create_temporal_splits>"""
import sys, pandas as pd, numpy as np
sys.path.insert(0, sys.argv[2])
from create_temporal_splits import assign_purged_splits
D = sys.argv[1]
PER = [(0,230,'early'),(231,460,'middle'),(461,690,'late'),(691,719,'future')]
def period(step):
    for lo,hi,n in PER:
        if lo<=step<=hi: return n
rep=["# Candidate B validation (seeds 0-2)\n"]; sup=[]
for s in range(3):
    d=f"{D}/seed_{s}/"
    a=pd.read_csv(d+'accounts.csv'); t=pd.read_csv(d+'transactions.csv'); al=pd.read_csv(d+'alert_transactions.csv')
    t['step']=(pd.to_datetime(t.tran_timestamp.str[:10])-pd.Timestamp('2017-01-01')).dt.days
    al['step']=(pd.to_datetime(al.tran_timestamp.str[:10])-pd.Timestamp('2017-01-01')).dt.days
    a['node_type']=np.where(a.bank_id!='bank_home','external',np.where(a.type=='O','organization','individual'))
    nt=a.set_index('acct_id').node_type
    fails=[]
    if t.tran_id.duplicated().any(): fails.append('duplicate tran_id')
    if (t.orig_acct==t.bene_acct).any(): fails.append('self loops')
    if not (t.orig_acct.isin(a.acct_id).all() and t.bene_acct.isin(a.acct_id).all()): fails.append('unknown account')
    if t.step.min()<0 or t.step.max()>719: fails.append('step range')
    if not (t.tran_timestamp.str[11:]=='00:00:00Z').all(): fails.append('intraday timestamps')
    if set(t.tx_type)!={'TRANSFER'}: fails.append('tx types '+str(set(t.tx_type)))
    # sar flag consistency between files
    if int(t.is_sar.sum())!=int((al.is_sar==True).sum()): fails.append('is_sar count mismatch tx vs alert file')
    # each alert group within one period
    g=al.groupby('alert_id').step.agg(['min','max']); g['pmin']=g['min'].map(period); g['pmax']=g['max'].map(period)
    straddle=int((g.pmin!=g.pmax).sum())
    if straddle: fails.append(f'{straddle} alert groups straddle period boundaries')
    per_groups=g.pmin.value_counts().reindex(['early','middle','late','future']).fillna(0).astype(int).to_dict()
    # observability
    o=t.orig_acct.map(nt); b=t.bene_acct.map(nt); ee=(o=='external')&(b=='external')
    vis=t[~ee]; sar_vis=vis[vis.is_sar]
    home_sar=pd.concat([sar_vis.orig_acct,sar_vis.bene_acct]); home_sar=home_sar[home_sar.map(nt)!='external']
    rep.append(f"## seed_{s}\n- accounts {len(a)} {a.node_type.value_counts().to_dict()}; transactions {len(t)}; SAR tx {int(t.is_sar.sum())} (observable to home bank: {len(sar_vis)}; ext-ext hidden: {int((t.is_sar&ee).sum())})")
    rep.append(f"- alert groups with transactions {g.shape[0]}/200; per period {per_groups}; straddling groups {straddle}")
    rep.append(f"- home-bank SAR accounts {home_sar.nunique()} (individual {int((home_sar.drop_duplicates().map(nt)=='individual').sum())}, organization {int((home_sar.drop_duplicates().map(nt)=='organization').sum())})")
    rep.append(f"- prior_sar_count==True: {int((a.prior_sar_count==True).sum())} (equals alert-group membership, NOT a usable feature)")
    rep.append(f"- integrity failures: {fails if fails else 0}\n")
    ev=pd.concat([sar_vis[['orig_acct','step']].rename(columns={'orig_acct':'a'}),sar_vis[['bene_acct','step']].rename(columns={'bene_acct':'a'})])
    ev=ev[ev.a.map(nt)!='external']
    for H in (7,14,30):
        asg,_=assign_purged_splits(H)
        for sp in ('train','validation','test'):
            cuts=[x['cutoff_step'] for x in asg if x['split']==sp]
            pos=0; accts=set()
            for c in cuts:
                p=set(ev[(ev.step>c)&(ev.step<=c+H)].a); pos+=len(p); accts|=p
            nhome=int((a.node_type!='external').sum())
            sup.append(dict(seed=s,horizon=H,partition=sp,cutoffs=len(cuts),examples=len(cuts)*nhome,positives=pos,pos_rate_pct=round(100*pos/(len(cuts)*nhome),4),distinct_pos_accts=len(accts)))
S=pd.DataFrame(sup)
rep.append("## Label support (home-bank accounts only; same weekly cutoffs and purged splits as Candidate A)\n")
rep.append("| Seed | H | Partition | Cutoffs | Examples | Positives | Pos % | Distinct pos. accts |\n|---:|---:|:---|---:|---:|---:|---:|---:|")
for r in S.itertuples(): rep.append(f"| {r.seed} | {r.horizon}d | {r.partition} | {r.cutoffs} | {r.examples:,} | {r.positives:,} | {r.pos_rate_pct:.4f} | {r.distinct_pos_accts} |")
open(f"{D}/../candidate_B_validation.md",'w').write("\n".join(rep)+"\n"); S.to_csv(f"{D}/../candidate_B_label_support.csv",index=False)
print("\n".join(rep))
