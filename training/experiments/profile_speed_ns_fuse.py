"""Export five measured full-scale CUDA steps for the existing trace analysis.

Do not run before the correctness gates. Uses the same model, stream and
chunked CE as run_binary_chassis; no evaluation or compilation in measured steps.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.profiler import profile, record_function, ProfilerActivity
import train as CH


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-file', required=True, type=Path)
    p.add_argument('--trace', required=True, type=Path)
    p.add_argument('--ns-dtype', choices=['fp32', 'fp16'], default='fp32')
    p.add_argument('--stage-a', choices=['eager', 'compile', 'triton'], default='eager')
    p.add_argument('--stage-b', choices=['eager', 'compile', 'triton'], default='eager')
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fast-sync', action='store_true')
    p.add_argument('--fast-fp16', action='store_true')
    p.add_argument('--fast-ns3', action='store_true')
    a = p.parse_args()
    assert torch.cuda.is_available(), 'CUDA GPU required'
    assert a.warmup >= 1
    CH.VOCAB, CH.CTX = 256, 512
    torch.manual_seed(a.seed)
    model = CH.Tiny(layers=12, dim=768, rotary=True).cuda()
    trainer = CH.BiVote(model, ns_dtype=a.ns_dtype, opt_stage_a=a.stage_a,
                        opt_stage_b=a.stage_b, fast_sync=a.fast_sync, fast_ns3=a.fast_ns3)
    stream = np.memmap(a.data_file, dtype=np.uint8, mode='r')
    batches = CH.SequentialBatches(stream, len(stream) - 2_000_000, 12, 512)

    def step(s):
        with record_function('step'):
            x = batches.next().cuda()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=a.fast_fp16):
                loss = CH.chunked_ce_loss(model, x[:, :-1], x[:, 1:])
            trainer.begin()
            loss.backward()
            with record_function('optimizer'):
                trainer.finish(done=s / 500)

    for s in range(a.warmup):
        step(s)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for s in range(a.warmup, a.warmup + 5):
            step(s)
            prof.step()
        torch.cuda.synchronize()
    a.trace.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(a.trace))
    print('TRACE', a.trace, 'GPU', torch.cuda.get_device_name(), 'flags', vars(a))


if __name__ == '__main__':
    main()
