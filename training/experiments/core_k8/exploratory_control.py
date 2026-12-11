"""Exploratory matched generator controls, after the locked primary screen.
No change to bank, thresholds, record schedule, RNG draw order, or query counts.
"""
from bank_sim import *
class CleanD1(D1):
    def record(self, rng, regime, novel=False, noise=.05):
        c=rng.randrange(256); k=4 if novel else rng.randrange(4); j=rng.randrange(2)
        suffix=(5*c+k).to_bytes(4,"big")
        context=self.signatures[c,k]+bytes([63*j,255*regime])+rng.randbytes(2)+suffix
        y=self.pi[c]^(128*j)^(85*regime)
        # Consume the exact same synthetic draw sequence as the stress stream.
        # Do not apply the flip.
        if rng.random()<noise:
            rng.choice((128,85,128^85))
        row=rng.randbytes(15)+context+bytes([y])
        return int.from_bytes(row[15:31],"big"),row[31]

if __name__=="__main__":
    seed=101
    d=CleanD1(seed)
    r=run(d.records(seed),seed,"exploratory_matched_clean_D1",
          {"record_bytes":32,"noise_probability":0,"regime_switch_bytes":2_500_000,
           "subtype_flag":63,"regime_flag":255},d.probes(seed))
    p=Path("exploratory-control.json")
    p.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))
