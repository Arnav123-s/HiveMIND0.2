"""Assemble the O4 census receipt from the recorded artifacts (no trainer calls)."""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, pathlib, statistics

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with gzip.open(p,"rt") as f:return [json.loads(x) for x in f]
def counter(values):return dict(sorted(collections.Counter(values).items()))
def hist_summary(es):
    lost=[x for x in es if x["loss_step"] is not None]
    r=[x["r"] for x in lost];age=[x["age"] for x in lost]
    def bins(v,limits):
        return {label:sum(lo<=x<=hi for x in v) for label,lo,hi in limits}
    return dict(births=len(es),losses=len(lost),censored=len(es)-len(lost),r0=sum(x==0 for x in r),
                r_positive=sum(x>0 for x in r),empty_delta=sum(e["m"]==0 for e in es),
                r_distribution=counter(r),age_distribution=counter(age),
                r_bins=bins(r,[("0",0,0),("1",1,1),("2-6",2,6),("7-31",7,31),("32-63",32,63),("64+",64,10**9)]),
                age_bins=bins(age,[("1",1,1),("2-3",2,3),("4-10",4,10),("11-32",11,32),("33-96",33,96),("97+",97,10**9)]),
                r_median=statistics.median(r) if r else None,r_max=max(r,default=None),
                age_median=statistics.median(age) if age else None,age_max=max(age,default=None),
                distinct_event_ids=len({x["id"] for x in lost}),
                distinct_complete_trajectory_targets=len({(x["task"],x["seed"],x["target_index"]) for x in lost}),
                distinct_complete_task_targets=len({(x["task"],x["target_index"]) for x in lost}),
                horizon_available=sum(x["horizon_available"] for x in lost),
                max_birth_cluster=max(collections.Counter(x["fix_step"] for x in es).values(),default=0),
                max_loss_cluster=max(collections.Counter(x["loss_step"] for x in lost).values(),default=0),
                max_within_trajectory_loss_cluster=max(collections.Counter((x["task"],x["seed"],x["loss_step"]) for x in lost).values(),default=0))
def arm_summary(events):
    valid=[r for r in events if set(r.get("arms",{}))=={"no_intervention","install_only","overwrite","sham"}]
    result={"registered":len(events),"complete_four_arm":len(valid)}
    for name,key,ck in (("immediate","panel_immediate","immediate_correct"),("horizon","panel_after_one","after_one_correct")):
        ev=[r for r in valid if all(r["arms"][a][key] is not None for a in r["arms"])]
        table={a:collections.Counter() for a in ("no_intervention","install_only","overwrite","sham")}
        per_event_excess=0
        for row in ev:
            t=row["target_index"]
            initial=row["arms"]["no_intervention"]["panel_immediate"]
            damage={}
            for a,d in row["arms"].items():
                panel=d[key]
                coll=sum(i!=t and x and not y for i,(x,y) in enumerate(zip(initial,panel)))
                damage[a]=coll
                table[a]["target_correct"]+=int(d[ck])
                table[a]["correct_panel_sum"]+=sum(panel)
                table[a]["collateral_breakage_from_loss"]+=coll
                table[a]["collateral_gain_from_loss"]+=sum(i!=t and not x and y for i,(x,y) in enumerate(zip(initial,panel)))
                table[a]["immediate_and_horizon_correct"]+=int(bool(d["immediate_correct"] and d["after_one_correct"]))
            per_event_excess+=damage["overwrite"]>max(damage["sham"],damage["no_intervention"])
        table={k:dict(v) for k,v in table.items()}
        out=dict(n=len(ev),panel_case_sum=sum(len(r["arms"]["no_intervention"][key]) for r in ev),arms=table,overwrite_excess_damage_events=per_event_excess)
        if ev:
            ov=table["overwrite"]; sh=table["sham"]; no=table["no_intervention"]
            out.update(overwrite_minus_no=ov["correct_panel_sum"]-no["correct_panel_sum"],
                       overwrite_minus_sham=ov["correct_panel_sum"]-sh["correct_panel_sum"],
                       excess_damage_over_both=ov["collateral_breakage_from_loss"]>max(sh["collateral_breakage_from_loss"],no["collateral_breakage_from_loss"]))
        result[name]=out
    return result
def chance_summary(es):
    complete=[x for x in es if x.get("chance",{}).get("complete")]
    exact=[x for x in complete if x["chance"]["method"].startswith("exact")]
    mc=[x for x in complete if x["chance"]["method"]=="iid_uniform_mc"]
    zero=[x for x in exact if x["chance"]["proven_zero"]]
    knownpositive=[x for x in complete if x["chance"]["hits"]>0 or any(e["recovered"] for e in x["chance"].get("endpoints",{}).values())]
    return dict(registered=len(es),complete=len(complete),exact_complete=len(exact),mc_complete=len(mc),
        proven_zero=len(zero),proven_positive=len(knownpositive),mc_zero_sample=sum(x["chance"]["hits"]==0 for x in mc),
        mc_zero_unresolved=sum(x["chance"]["hits"]==0 and x not in knownpositive for x in mc),
        exact_assignments=sum(x["chance"]["tested"] for x in exact),
        mc_draws=sum(x["chance"]["tested"] for x in mc),
        possible_zero_upper=len(es)-len(knownpositive))
def route(name,status,**evidence):return dict(trigger=name,status=status,**evidence)

def assemble(root):
    manifest=read(root/"manifest.json"); funnel=read(root/"funnel.json")
    raw=rows(root/"catalogue.jsonl.gz")
    admitted=[x for x in raw if x["admitted"]]
    cohort=[x for x in admitted if x["loss_step"] is not None][:256]
    shards=[read(root/"diagnostics"/f"shard_{i}.json") for i in range(4)]
    resources=[read(root/"diagnostics"/f"shard_{i}.resource.json") for i in range(4)]
    results=[]
    expected=[r["id"] for r in cohort]
    for i,s in enumerate(shards):
        expected_slice=cohort[64*i:64*(i+1)]
        observed=s["events"]
        n=len(observed)
        assert [r["id"] for r in observed]==[x["id"] for x in expected_slice[:n]]
        assert s["unfinished_event_ids"]==[x["id"] for x in expected_slice[n:]]
        results.extend(observed)
        for e in expected_slice[n:]:
            results.append(dict(e,status="BLOCKED",error="registered diagnostic resource cap",
                                heavy_selected=e["id"] in s["heavy_ids"],
                                positive_r_supplement_selected=e["id"] in s["positive_r_supplement_ids"]))
    assert [r["id"] for r in results]==expected
    attr=[r.get("attribution",{}) for r in results]
    blocked=[r for r in results if r.get("status")=="BLOCKED"]
    classes=counter(a.get("class","BLOCKED") for a in attr)
    no_single=sum(bool(a.get("exhaustive_singles") and not a.get("single_witness")) for a in attr)
    witnesses=sum(bool(a.get("single_witness")) for a in attr)
    joint_preserved=sum(a.get("joint_preserves_target") is True for a in attr)
    overlap=sum(a.get("nonmonotone_A_with_joint_preserved") is True for a in attr)
    heavy_ids={x for s in shards for x in s["heavy_ids"]}
    positive_ids={x for s in shards for x in s["positive_r_supplement_ids"]}
    heavy=[x for x in results if x["id"] in heavy_ids]
    positive=[x for x in results if x["id"] in positive_ids]
    ch0=chance_summary([x for x in results if x.get("r")==0])
    chp=chance_summary(positive)
    h=arm_summary(heavy); p=arm_summary(positive)
    sec=collections.Counter(); calls=collections.Counter(); readbytes=0
    for x in results:
        timer=x.get("timings",{});sec.update(timer.get("seconds",{}));calls.update(timer.get("calls",{}));readbytes+=timer.get("io_read_bytes",0)
    timing={k:dict(seconds=sec[k],calls=calls[k],mean_ms=1000*sec[k]/calls[k] if calls[k] else None) for k in sorted(sec)}
    cov=hist_summary(admitted); pilot=hist_summary(cohort)
    routes=[
      route("empty individual-switch attribution >50%","FIRED" if no_single>128 else "NOT_FIRED" if 256-witnesses<=128 else "INDETERMINATE",proven_empty=no_single,possible_empty_upper=256-witnesses,denominator=256),
      route("r=0 >50% natural-loss population","FIRED" if cov["r0"]*2>cov["losses"] else "NOT_FIRED",r0=cov["r0"],losses=cov["losses"]),
      route("substantial proven positive-r q=0 (>=25% pilot supplemental stratum)","FIRED" if chp["proven_zero"]*4>=len(positive) else "NOT_FIRED" if chp["possible_zero_upper"]*4<len(positive) else "INDETERMINATE",**chp),
      route("overwrite collateral exceeds both controls","FIRED" if any(g[c].get("excess_damage_over_both") for g in (h,p) for c in ("immediate","horizon")) else "INDETERMINATE" if h["complete_four_arm"]<len(heavy) or p["complete_four_arm"]<len(positive) else "NOT_FIRED",per_stratum={"primary":h,"positive_r":p}),
      route("nonpositive net panel despite recovery","FIRED" if any(g[c]["n"] and g[c]["arms"]["overwrite"]["target_correct"]>g[c]["arms"]["no_intervention"]["target_correct"] and (g[c]["overwrite_minus_no"]<=0 or g[c]["overwrite_minus_sham"]<=0) for g in (h,p) for c in ("immediate","horizon")) else "INDETERMINATE" if h["complete_four_arm"]<len(heavy) or p["complete_four_arm"]<len(positive) else "NOT_FIRED",per_stratum={"primary":h,"positive_r":p}),
      route("large r tail exceeds exact chance enumeration budget","FIRED" if any(x["r"]>6 for x in cohort) else "NOT_FIRED",pilot_gt6=sum(x["r"]>6 for x in cohort),pool_gt6=sum(x["r"] is not None and x["r"]>6 for x in admitted),pool_max=cov["r_max"]),
      route("census shortfall or missing event histories","NOT_FIRED" if len(admitted)>=1000 and cov["losses"]>=256 and not blocked else "FIRED",admitted_births=len(admitted),complete_losses=cov["losses"],blocked_diagnostic=len(blocked))]
    report=dict(status="PASS_CENSUS_PILOT_NOT_SCORED" if not blocked else "CENSUS_COMPLETE_DIAGNOSTICS_BLOCKED",
        source_commit=manifest["source_commit"],gamma=manifest["config"]["gamma"],manifest_sha256=sha(root/"manifest.json"),
        gate0=read(root/"gate0.json")["status"],stock_control=read(root/"stock_control.json")["status"],
        structural_verification=read(root/"verification.json")["status"],checkpoint_verification=read(root/"checkpoint_verification.json")["status"],
        diagnostic_verification=read(root/"diagnostic_verification.json")["status"],
        released_structural_verification=read(root/"released_verification.json")["status"],
        released_diagnostic_verification=read(root/"released_diagnostic_verification.json")["status"],
        funnel=funnel,populations={"all_births":hist_summary(raw),"admitted":cov,"diagnostic_256":pilot},
        diagnostic_by_trajectory=counter(f"{x['task']}:{x['seed']}" for x in cohort),
        attribution=dict(registered=256,classes=classes,joint_preserved_class_C_property=joint_preserved,A_C_overlap=overlap,
            proven_no_necessary_single=no_single,witnessed_single=witnesses,possible_no_single_upper=256-witnesses,
            singles_tested=sum(x.get("singles_tested",0) for x in attr),singles_total=sum(x.get("singles_total",0) for x in attr),
            by_r0=counter(r.get("attribution",{}).get("class","BLOCKED") for r in results if r.get("r")==0),
            by_r_positive=counter(r.get("attribution",{}).get("class","BLOCKED") for r in results if r.get("r",0)>0),
            empty_delta=sum(x["m"]==0 for x in cohort),unresolved_or_blocked=256-witnesses-no_single),
        interference=dict(full_admitted_identity_q0_logical=cov["r0"],identity_denominator=cov["losses"],
                          native_identity=ch0,positive_r_supplement=chp,
                          pilot_exact_proven_zero=ch0["proven_zero"]+chp["proven_zero"],
                          pilot_proven_positive=chp["proven_positive"],pilot_possible_zero_upper=ch0["possible_zero_upper"]+chp["possible_zero_upper"]),
        immediate_whole_delta_overwrite=dict(registered=len(cohort),verified_identity_wrong=ch0["proven_zero"],
            positive_r_measured=p["immediate"]["n"],positive_r_recovered=p["immediate"]["arms"].get("overwrite",{}).get("target_correct",0),
            total_measured=ch0["proven_zero"]+p["immediate"]["n"],total_recovered=p["immediate"]["arms"].get("overwrite",{}).get("target_correct",0)),
        matched_control=read(root/"diagnostic_materialization.json"),controls={"primary_32":h,"positive_r_19":p},
        timings=dict(operations=timing,checkpoint_read_bytes=readbytes,shards=resources,
                     note="Operations measured across diagnostic workers; nested chance sweep includes sub-operations; sums are CPU-worker elapsed, not one wall clock."),
        routing=routes,blocked_diagnostic_ids=[x["id"] for x in blocked],
        limitations=["Unscored prospective pilot; selected first256 are one trajectory, recurrent targets; no population inference or B verdict.",
                     "Class A witness, B/C exhaustive, separately count all joint-preserved and A/C overlap.",
                     "Positive-r supplement selected by pre-intervention r among the fixed same 256, never replaces primary 32 or denominator.",
                     "No full 256 scored restoration, no chance claim on unmeasured positive-r population, one native commit horizon."],
        files={str(x.relative_to(root)):sha(x) for x in sorted(root.rglob("*")) if x.is_file() and x.name not in ("receipt.json","O4_NATURAL_CORRECTION_CENSUS.md","SHA256SUMS")})
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=pathlib.Path);p.add_argument("--output",type=pathlib.Path,required=True)
    a=p.parse_args();r=assemble(a.root);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
