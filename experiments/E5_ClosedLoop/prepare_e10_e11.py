from pathlib import Path

src = Path("src/causal/e5c69_final_frozen_independent_validation.py")
dst = Path("src/causal/e10_e11_final_validation.py")

s = src.read_text(encoding="utf-8")

s = s.replace(
    " seed_rows=[]",
    " seed_rows=[]\n diagnostics=[]\n chains=[]\n matched=[]\n predictions=[]",
    1
)

anchor = "   for name,(s,d) in policies.items():"

assert s.count(anchor) == 1

extra = """
   pairs=[(r['parent'],r['child']) for r in rows]
   ranked=set(pairs)
   both={e for e in truth if e[0] in chosen and e[1] in chosen}
   top1=truth & ranked

   campaigns_gt={}
   for r in ground:
    if r['predecessor_event_id']:
     campaigns_gt.setdefault(r['campaign_id'],set()).add(
      (r['predecessor_event_id'],r['event_id']))

   for name,(s,d) in policies.items():
    keep=gp>=np.where(dense,d,s)
    accepted={pairs[i] for i in np.flatnonzero(keep)}
    recovered=truth & accepted

    diagnostics.append({
     'scenario':scenario,'seed':seed,'policy':name,
     'reference_edges':len(truth),
     'child_selected':sum(e[1] in chosen for e in truth),
     'both_endpoints':len(both),
     'correct_top1':len(top1),
     'correct_accepted':len(recovered),
     'false_accepted':len(accepted-truth)
    })

    counts=[len(es & recovered) for es in campaigns_gt.values()]
    chains.append({
     'scenario':scenario,'seed':seed,'policy':name,
     'campaigns':len(counts),
     'complete_chains':sum(
      es <= recovered for es in campaigns_gt.values()),
     'partial_chains':sum(
      0 < len(es & recovered) < len(es)
      for es in campaigns_gt.values()),
     'zero_recovery':sum(x==0 for x in counts),
     'mean_edge_coverage':float(np.mean([
      len(es & recovered)/len(es)
      for es in campaigns_gt.values()]))
    })

   # Compare global and density-adjusted rankings at
   # the conservative policy's observed FP budget.
   target=int(np.count_nonzero(
    (gp>=np.where(dense,cd,cs)) & ~correct))

   for name,score in [
    ('Global',gp),
    ('DensityAware',gp-np.where(dense,cd,cs))
   ]:
    order=np.argsort(-score,kind='stable')
    tp=fp=0
    for i in order:
     if correct[i]:
      tp+=1
     elif fp<target:
      fp+=1
     else:
      break
    matched.append({
     'scenario':scenario,'seed':seed,'policy':name,
     'target_fp':target,**metrics(tp,fp,len(truth))
    })

   for i in range(len(rows)):
    predictions.append((
     scenario,seed,float(gp[i]),
     float(gp[i]-np.where(dense,cd,cs)[i]),
     int(correct[i])
    ))

"""

s = s.replace(anchor, extra + anchor, 1)

anchor2 = " write_csv(a.output/'seed_metrics.csv',seed_rows)"
assert s.count(anchor2) == 1

extra2 = """
 write_csv(a.output/'failure_decomposition.csv',diagnostics)
 write_csv(a.output/'chain_recovery.csv',chains)
 write_csv(a.output/'matched_fp.csv',matched)

 # Pooled PR and selective-risk curves.
 curve=[]
 total_truth=sum(
  r['reference_edges'] for r in diagnostics
  if r['policy']=='Global')

 arr=np.asarray([
  (p[2],p[3],p[4]) for p in predictions
 ],dtype=float)

 for name,col in [('Global',0),('DensityAware',1)]:
  order=np.argsort(-arr[:,col],kind='stable')
  scores=arr[order,col]
  tp=np.cumsum(arr[order,2])
  fp=np.arange(1,len(order)+1)-tp

  # Evaluate complete score groups, avoiding split ties.
  ends=np.flatnonzero(
   np.r_[scores[:-1]!=scores[1:],True])

  curve.append({
   'policy':name,'threshold':float('inf'),
   'coverage':0.,'risk':0.,
   **metrics(0,0,total_truth)
  })

  for j in ends:
   t=int(tp[j]);f=int(fp[j])
   curve.append({
    'policy':name,'threshold':float(scores[j]),
    'coverage':float((j+1)/len(order)),
    'risk':float(f/(j+1)),
    **metrics(t,f,total_truth)
   })

 write_csv(a.output/'precision_recall.csv',curve)
 write_csv(a.output/'risk_coverage.csv',curve)

 # Paired bootstrap over seed clusters.
 differences=[]
 for seed in SEEDS:
  g=sum(r['tp'] for r in matched
        if r['seed']==seed and r['policy']=='Global')
  d=sum(r['tp'] for r in matched
        if r['seed']==seed and r['policy']=='DensityAware')
  differences.append(d-g)

 rng=np.random.default_rng(20261130)
 boot=rng.choice(differences,
                 size=(20000,len(differences)),
                 replace=True).mean(axis=1)

 stats=[{
  'comparison':'DensityAware minus Global',
  'metric':'matched_FP_TP_difference_per_seed_cluster',
  'mean_difference':float(np.mean(differences)),
  'ci_lower':float(np.quantile(boot,.025)),
  'ci_upper':float(np.quantile(boot,.975))
 }]

 write_csv(a.output/'paired_statistics.csv',stats)

 print('E10 MATCHED FP:')
 for name in ('Global','DensityAware'):
  rr=[r for r in matched if r['policy']==name]
  print(name,'TP=',sum(r['tp'] for r in rr),
        'FP=',sum(r['fp'] for r in rr))

 print('E11 CHAIN RECOVERY:')
 for name in policies:
  rr=[r for r in chains if r['policy']==name]
  print(name,
        'Complete=',sum(r['complete_chains'] for r in rr),
        'Partial=',sum(r['partial_chains'] for r in rr),
        'Total=',sum(r['campaigns'] for r in rr))

 print('PAIRED STATISTICS:',stats)

"""

s = s.replace(anchor2, extra2 + anchor2, 1)
dst.write_text(s,encoding="utf-8")

print("CREATED:",dst)
