"""Read-only packet check. No model creation, parameter updates or remote calls."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from training.experiments.k27 import ARMS, BLOCK, SEED, WIDTH
from training.experiments.k27.data import DOMAINS, load
from training.experiments.k27.decision import decide, require
from training.experiments.k27.replay import Replay


def read(name):
    return json.loads((HERE / name).read_text())


def origins(arm, sessions):
    """Count actual old-domain exposures and survivors, outside the learner."""
    pool = Replay(arm, SEED)
    source, after_acquisition, remaining = {}, Counter(), []
    for i, raw in enumerate(sessions):
        _, old = pool.session(raw, lambda _: None)
        if i >= BLOCK:
            after_acquisition.update(source[row] for row in old)
        for j in range(0, len(raw)-1, WIDTH):
            row = raw[j:j+WIDTH+1]
            require(row not in source, "ambiguous source")
            source[row] = DOMAINS[i // BLOCK]
        if (i + 1) % BLOCK == 0:
            remaining.append(sum(source[x] == DOMAINS[0] for x in pool.rows))
    return dict(news_replays_after_80=after_acquisition[DOMAINS[0]], news_slots=remaining)


def main(archive):
    check = read("check/preflight.json")
    require(check == read("pilot/preflight.json"), "different preflights")
    for path, expected in check["sources"].items():
        require(sha256((ROOT / path).read_bytes()).hexdigest() == expected, path)
    for where in ("check", "pilot"):
        cases = ElementTree.parse(HERE / where / "tests.xml").findall(".//testcase")
        require(len(cases) == check["passed"] == 69 and not any(map(len, cases)), where)
    sessions, panels = load(archive)
    pair, result = read("pilot/arms.json"), read("pilot/pilot.json")
    decision = decide(pair, sessions, panels)
    require("arms" in decision and all(result[k] == v for k, v in decision.items()), "decision")
    workers = [row["pid"] for a in ARMS for row in pair[a]["sessions"]]
    require(len(set(workers)) == 800, "worker reuse")
    require(all(r["slots"] == s["slots"] for r, s in zip(pair["reservoir"]["sessions"],
                                                        pair["simhash"]["sessions"])), "slots")
    suite = read("suite.json")
    for kind in ("failed", "errors"):
        require(set(suite["tip"][kind]) <= set(suite["base"][kind]), kind)
    print(decision["action"], decision["reason"])
    for arm in ARMS:
        print(arm, origins(arm, sessions))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
