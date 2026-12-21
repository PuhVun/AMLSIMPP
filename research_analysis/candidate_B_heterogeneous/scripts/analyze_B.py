import pandas as pd, numpy as np, sys
s=sys.argv[1]; d=f'outputs/research_candidate_B/seed_{s}/'
a=pd.read_csv(d+'accounts.csv'); t=pd.read_csv(d+'transactions.csv')
print(a.columns.tolist()[:12])
a['node_type']=np.where(a.bank_id!='bank_home','external',np.where(a.type=='O','organization','individual'))
print(a.node_type.value_counts().to_dict(), a.groupby('node_type').bank_id.unique().to_dict())
t['step']=(pd.to_datetime(t.tran_timestamp.str[:10])-pd.Timestamp('2017-01-01')).dt.days
print('tx',len(t),'types',t.tx_type.value_counts().to_dict(),'sar tx',int(t.is_sar.sum()), 'step range',t.step.min(),t.step.max())
nt=a.set_index('acct_id').node_type
t['o']=t.orig_acct.map(nt); t['b']=t.bene_acct.map(nt)
print(pd.crosstab(t.o,t.b))
sar=t[t.is_sar]; print('SAR tx by endpoint types'); print(pd.crosstab(sar.o,sar.b))
ext_ext=((t.o=='external')&(t.b=='external'))
print('ext-ext tx',int(ext_ext.sum()),'of which SAR',int((ext_ext&t.is_sar).sum()))
sa=pd.concat([sar.orig_acct,sar.bene_acct]).unique(); a['sar']=a.acct_id.isin(sa)
print('SAR rate by node type', a.groupby('node_type').sar.mean().round(4).to_dict(), a.groupby('node_type').sar.sum().to_dict())
deg=pd.concat([t.orig_acct,t.bene_acct]).value_counts(); a['deg']=a.acct_id.map(deg).fillna(0)
print('mean degree by type', a.groupby('node_type').deg.mean().round(1).to_dict())
al=pd.read_csv(d+'alert_transactions.csv'); print('alert groups with tx',al.alert_id.nunique(),'of',pd.read_csv(d+'alert_accounts.csv').alert_id.nunique())
print('prior_sar_count true:',int((a.prior_sar_count==True).sum()))
w=al.copy(); w['step']=(pd.to_datetime(w.tran_timestamp.str[:10])-pd.Timestamp('2017-01-01')).dt.days
print('SAR tx per period', pd.cut(w.step,[-1,230,460,690,719],labels=['early','mid','late','future']).value_counts().sort_index().to_dict())
