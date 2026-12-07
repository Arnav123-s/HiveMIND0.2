"""Verify and summarize the saved four-arm experiment without retraining."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from training.experiments import addition_memory as m
from training.experiments import addition_memory_links as r

KEYS = ("probe_c2w","probe_w2c","heldout_a_pre","heldout_a_post","heldout_b")
POOL_KEYS = ("ordinary_pool","frozen","provisional","mutes","redesigned_links","shortcuts","pool","expired")


def pattern(d):
    return m.Pattern(**d)


def state(d):
    def switch(s):
        assert s["link"] is None
        return m.Switch(s["id"],pattern(s["scope"]),s["vote"])
    return m.PredictionState(tuple(map(switch,d["frozen"])),tuple(map(switch,d["provisional"])),
                             tuple(m.Mute(g["target"],pattern(g["scope"])) for g in d["mutes"]))


def policy_for(arm,d):
    p=r.Policy(arm)
    p.links=[r.Pair(l["a"],l["b"],pattern(l["scope"]),l["vote"]) for l in d["links"]]
    p.mutes=[m.Mute(g["target"],pattern(g["scope"])) for g in d["mute_links"]]
    return p


def audit(row, artifact):
    """Re-evaluate saved prediction artifacts, including direct final ablation."""
    a,b,ha,hb,bank=m.make_stream(row["seed"])
    xs=np.array(ha+hb+bank,np.uint64)
    ys=np.array([m.rule(x,0) for x in ha]+[m.rule(x,1) for x in hb]+[m.rule(x,0) for x in bank])
    p=state(artifact["prediction"])
    pol=policy_for(row["arm"],artifact)
    on=pol.winners(xs,r.base_score(r.Tallies(xs).score(p)))==ys
    assert [int(on[:1000].sum()),int(on[1000:2000].sum()),int(on[2000:].sum())]==[
        row["heldout_a_post"],row["heldout_b"],row["probe_correct_curve"][-1]]
    if row["diagnostic"] is None:
        return None
    off=pol.winners(xs,r.base_score(r.Tallies(xs).score(pol.off_state(p))),True)==ys
    d=row["diagnostic"]
    assert [int(off[:1000].sum()),int(off[1000:2000].sum()),int(off[2000:].sum())]==[
        d["heldout_a_post"],d["heldout_b"],d["probe_correct_curve"][-1]]
    return {"probe_on_to_off_c2w":int((on[2000:] & ~off[2000:]).sum()),
            "probe_on_to_off_w2c":int((~on[2000:] & off[2000:]).sum()),
            "a_off_minus_on":int(off[:1000].sum()-on[:1000].sum()),
            "b_off_minus_on":int(off[1000:2000].sum()-on[1000:2000].sum())}


def replay_guards(row, artifact):
    """Independent post-run ledger replay for every run that admitted a predictive link."""
    if not row["redesigned_links"]:
        return 0
    logs=artifact["event_log"]
    xs=np.array([int(e["x"],16) for e in logs],np.uint64)
    ys=np.array([e["label"] for e in logs])
    sc=r.Tallies(xs)
    p=m.PredictionState()
    pol=r.Policy(row["arm"])
    previous=pol.winners(xs,r.base_score(sc.score(p)))
    transitions=0
    for i,e in enumerate(logs):
        x,y=int(xs[i]),int(ys[i])
        def check():
            nonlocal previous,transitions
            after=pol.winners(xs,r.base_score(sc.score(p)))
            assert not np.any((previous[:i]==ys[:i]) & (after[:i]!=ys[:i])), (row["arm"],row["seed"],i)
            previous=after
            transitions+=1
        for change in e["lifecycle"]:
            if change["outcome"]=="deferred":
                continue
            ids=set(change["ids"])
            new=state({"frozen":change["switches"],"provisional":[],"mutes":[]}).frozen
            p=m.replace(p,provisional=tuple(s for s in p.provisional if s.id not in ids),
                        frozen=p.frozen+new)
            check()
        for d in e.get("redesigned_links",[]):
            link=r.Pair(d["a"],d["b"],pattern(d["scope"]),d["vote"])
            by_id={s.id:s for s in p.frozen}
            a,b=by_id[link.a],by_id[link.b]
            before=m.predict(x,p)
            assert pol.winner(x,p,before)!=y
            assert m.fires(x,a,p) and m.fires(x,b,p)
            assert r.joint(a.scope,b.scope)==link.scope
            first=0 if e["phase"]==0 else 1000
            hist=xs[first:i+1]
            yh=ys[first:i+1]
            ma,mb=r.match(hist,a.scope),r.match(hist,b.scope)
            both=ma&mb
            assert both.sum()>=m.MIN_SUPPORT
            assert min((ma&~both).sum(),(mb&~both).sum())>=m.MIN_SUPPORT
            precision=(yh[both]==y).mean()
            cmp=(yh[ma]==y).mean()
            if row["arm"]=="tie_locked":
                assert before==0
                cmp=max(cmp,(yh[mb]==y).mean())
                pol.links.append(link)
                assert pol.winner(x,p,before)==y
            else:
                assert before>0 and y==-1 and a.vote==1
                assert not np.any(r.match(xs[:i],link.scope) & (ys[:i]==a.vote))
                gate=m.Mute(a.id,link.scope)
                p=m.replace(p,mutes=p.mutes+(gate,))
                pol.links.append(link)
                pol.mutes.append(gate)
                assert m.predict(x,p)==before-1
            assert precision-cmp>=m.MIN_LIFT-1e-12
            check()
        if e["committed_switches"] or e["committed_mutes"]:
            additions=state({"frozen":[],"provisional":e["committed_switches"],"mutes":e["committed_mutes"]})
            p=m.replace(p,provisional=p.provisional+additions.provisional,mutes=p.mutes+additions.mutes)
            check()
        assert m.predict(x,p)==e["after"]
    assert p==state(artifact["prediction"])
    assert pol.links==policy_for(row["arm"],artifact).links
    return transitions


def med(xs):
    return float(np.median(xs))


def endpoints(rs):
    return {**{k:{"sum":sum(a[k] for a in rs),"median":med([a[k] for a in rs])} for k in KEYS},
            "margin_split":np.sum([a["margin_split"] for a in rs],axis=0).tolist(),
            "a_drop_median":med([a["heldout_a_pre"]-a["heldout_a_post"] for a in rs]),
            "rare_margin_post":np.median([a["rare_margin_trajectory"][-1] for a in rs],axis=0).tolist(),
            "acquisition_first_median":med([next(i for i,v in enumerate(a["b_curve"]) if v>=a["heldout_b"]) for a in rs]),
            "acquisition_sustained_median":med([1+max((i for i,v in enumerate(a["b_curve"]) if v<a["heldout_b"]),default=-1) for a in rs])}


def paired(rs,bs):
    matched=[]
    for seed,(a,b) in enumerate(zip(rs,bs)):
        target=max(v for v in set(a["b_curve"])&set(b["b_curve"]) if v<=min(a["heldout_b"],b["heldout_b"]))
        ai,bi=a["b_curve"].index(target),b["b_curve"].index(target)
        matched.append({"seed":seed,"target":target,"arm_event":ai,"baseline_event":bi,
                        "arm_c2w":a["probe_c2w_curve"][ai],"baseline_c2w":b["probe_c2w_curve"][bi],
                        "arm_drop":a["heldout_a_pre"]-a["a_curve"][ai],
                        "baseline_drop":b["heldout_a_pre"]-b["a_curve"][bi]})
    diffs={k:[a[k]-b[k] for a,b in zip(rs,bs)] for k in KEYS}
    return {"differences":{k:{"per_seed":v,"sum":sum(v),"median":med(v),
                              "negative":sum(d<0 for d in v),"zero":sum(d==0 for d in v),"positive":sum(d>0 for d in v),
                              "wilcoxon":m.wilcoxon(v)} for k,v in diffs.items()},
            "matched":matched,
            "matched_summary":{"target_median":med([a["target"] for a in matched]),
                               "arm_c2w":sum(a["arm_c2w"] for a in matched),
                               "baseline_c2w":sum(a["baseline_c2w"] for a in matched),
                               "arm_drop_median":med([a["arm_drop"] for a in matched]),
                               "baseline_drop_median":med([a["baseline_drop"] for a in matched]),
                               "arm_event_median":med([a["arm_event"] for a in matched]),
                               "baseline_event_median":med([a["baseline_event"] for a in matched]),
                               "wilcoxon_c2w":m.wilcoxon([a["arm_c2w"]-a["baseline_c2w"] for a in matched]),
                               "wilcoxon_drop":m.wilcoxon([a["arm_drop"]-a["baseline_drop"] for a in matched])}}


def main():
    out=r.OUT
    rows=json.loads((out/"metrics.json").read_text())
    assert len(rows)==80
    groups={arm:sorted((a for a in rows if a["arm"]==arm),key=lambda a:a["seed"]) for arm in r.ARMS}
    base=groups["no_links"]
    parent=json.loads(Path("training/reports/addition_memory.json").read_text())
    old={a["seed"]:a for a in parent["runs"] if a["arm"]=="no_links"}
    manifest={}
    direct={}
    replay={}
    for row in rows:
        path=out/f'{row["arm"]}-{row["seed"]:02}.json.gz'
        data=path.read_bytes()
        manifest[path.name]=hashlib.sha256(data).hexdigest()
        artifact=json.loads(gzip.decompress(data))
        assert artifact["metrics"]==row
        assert row["stream_sha256"]==old[row["seed"]]["stream_sha256"]
        assert row["ledger_losses"]==0
        assert row["event_log_sha256"]==hashlib.sha256(m.canonical(artifact["event_log"])).hexdigest()
        if row["arm"] in ("no_links","exact"):
            baseline=old[row["seed"]]
            for k in KEYS+("frozen","provisional","mutes","expired","a_curve","b_curve","probe_c2w_curve","probe_w2c_curve","probe_correct_curve"):
                assert row[k]==baseline[k],(row["seed"],k)
            stripped=[{k:v for k,v in e.items() if not k.startswith("probe_")} for e in baseline["event_log"]]
            assert stripped==artifact["event_log"],row["seed"]
        transitions=replay_guards(row,artifact)
        if transitions:
            replay[path.name]=transitions
        d=audit(row,artifact)
        if d is not None:
            direct.setdefault(row["arm"],[]).append(d)
    summary={}
    for arm,rs in groups.items():
        summary[arm]={**endpoints(rs),
                      **{k:{"sum":sum(a[k] for a in rs),"median":med([a[k] for a in rs])} for k in POOL_KEYS},
                      "pool_paired_deltas":[a["pool"]-b["pool"] for a,b in zip(rs,base)],
                      "ordinary_pool_paired_deltas":[a["ordinary_pool"]-b["ordinary_pool"] for a,b in zip(rs,base)],
                      "ledger_losses":sum(a["ledger_losses"] for a in rs),
                      "cap_exceeded_b":sum(a["outcomes_b"].get("cap_exceeded",0) for a in rs),
                      "headroom_rejected_b":sum(a["outcomes_b"].get("headroom_rejected",0) for a in rs),
                      "expiry_outcomes_b":{k:sum(a["expiry_outcomes_b"][k] for a in rs) for k in m.EXPIRY_OUTCOMES},
                      "paired":paired(rs,base),
                      "admissions_by_seed":[a["redesigned_links"] for a in rs]}
        if arm in direct:
            ds=[a["diagnostic"] for a in rs]
            summary[arm]["diagnostic"]={**endpoints(ds),"paired":paired(ds,base),
                                        "final_direct_ablation":{k:sum(a[k] for a in direct[arm]) for k in direct[arm][0]}}
    exact=groups["exact"]
    summary["exact"]["equality"]={"mismatches":sum(a["mismatches"] for a in exact),
                                   "checks":sum(a["equality_checks"] for a in exact),
                                   "trigger_rows":sum(a["shortcut_trigger_rows"] for a in exact),
                                   "paired_vote_hash_matches":sum(a["vote_sha256"]==b["vote_sha256"] for a,b in zip(exact,base)),
                                   "baseline_seconds":sum(a["base_seconds"] for a in exact),
                                   "shortcut_seconds":sum(a["shortcut_seconds"] for a in exact),
                                   "wall_ratio":sum(a["shortcut_seconds"] for a in exact)/sum(a["base_seconds"] for a in exact)}
    summary["configuration"]={"parent":"c6fc07818e53b103eb252629f880a1d27a4001dc","seeds":list(range(20)),
                              "events_per_phase":1000,"heldout_per_phase":1000,"probe_n":800,"q":parent["summary"]["q"],
                              "width":m.WIDTH,"cap":m.CAP,"ttl":m.TTL,"pool":m.POOL,"ledger_capacity":20000,
                              "min_support":m.MIN_SUPPORT,"min_lift":m.MIN_LIFT,
                              "max_literals":m.MAX_LITERALS,"max_rewires":m.MAX_REWIRES,"min_distance":m.MIN_DISTANCE}
    summary["artifact_sha256"]=manifest
    summary["independent_guard_replay_transitions"]=replay
    (out/"summary.json").write_bytes(m.canonical(summary)+b"\n")
    print("Verified 80 artifacts, all stream hashes, 40 complete baseline/shortcut training receipts, and final predictions.")
    for arm in r.ARMS:
        print(arm,json.dumps({k:v for k,v in summary[arm].items() if k not in ("paired","diagnostic")},indent=2))


if __name__=="__main__":
    main()
