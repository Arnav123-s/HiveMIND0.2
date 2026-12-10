"""Resource audit wrapper for already-registered pilot diagnostic shards."""
import json,os,pathlib,resource,subprocess,sys,time
base=pathlib.Path(__file__).resolve().parent
root=base.parent
shard=int(sys.argv[1])
prefix=base/f"shard_{shard}"
events=base/f"events_{shard}.jsonl"
rows=[json.loads(line) for line in events.read_text().splitlines() if line]
heavy=sum(r.get("heavy_diagnostic",False) for r in rows)
cmd=["/workspace/HiveMIND0.2/.venv/bin/python","-m","training.experiments.o4_diagnostics",
     "--events",str(events),"--panels",str(root/"panels.json"),"--out",str(prefix)+".json",
     "--gamma",".98","--diagnostic-seed","831177","--heavy-count",str(heavy),
     "--max-singles","4096","--max-wall-s","1200","--exact-r-max","6","--mc-draws","32",
     "--manifest",str(prefix)+".manifest.json","--shard-id",str(shard)]
env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
start=time.monotonic()
with open(str(prefix)+".log","w") as log:
    result=subprocess.run(cmd,cwd="/workspace/scratch/o4/build",env=env,stdout=log,stderr=subprocess.STDOUT)
ru=resource.getrusage(resource.RUSAGE_CHILDREN)
record=dict(shard=shard,exit_code=result.returncode,wall_seconds=time.monotonic()-start,
            max_rss_kib=ru.ru_maxrss,user_seconds=ru.ru_utime,system_seconds=ru.ru_stime,
            major_page_faults=ru.ru_majflt,minor_page_faults=ru.ru_minflt,cmd=cmd)
pathlib.Path(str(prefix)+".resource.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
sys.exit(result.returncode)
