'''
This file contains the code to benchmark Triton implementation of the FlashAttention2 with PyTorch's implementation of Attention.

'''
#%% Imports:

import contextlib
import datetime
import subprocess
import time
from pathlib import Path

import numpy as np
import triton

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from cs336_systems.flash_attention2_triton import FlashAttention2Triton

#%% Global variables:

DTYPES = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}

_PASSES = ('fwd', 'bwd', 'fwd+bwd')

_STATS = {'median': np.median, 'mean': np.mean}

# PyTorch baselines: name -> (context manager factory, description):
_TORCH_BASELINES = {
    'optimal': (contextlib.nullcontext, 'PyTorch SDPA, backend chosen by the dispatcher (FlashAttention, cuDNN, memory-efficient, or math)'),
    'math': (lambda: sdpa_kernel(SDPBackend.MATH), 'PyTorch SDPA pinned to the math backend (no FlashAttention; materializes the N x N scores)'),
}

#%% Utilities:

def _do_bench_cpu(fn, grad_to_none=None, warmup=25, rep=100, return_mode='median'):
    '''
    Function to implement a CPU version of the triton.testing.do_bench() method.

    Parameters
    ----------
    fn: callable
        To benchmark without any input arguments.
    grad_to_none: list of tensors, optional
        To reset their gradients between benchmarking iterations. The default is None.
    warmup: int, optional
        Duration of warmup iterations in milliseconds before benchmarking. The default is 25.
    rep: float, optional
        Duration of benchmarking iterations in milliseconds. The default is 100.
    return_mode: str, optional
        Benchmarking statistic to report: 'median', 'mean', or 'all' (every timed iteration, as triton.testing.do_bench). The default is 'median'.

    Returns
    -------
    stat: float or list of floats
        Measured benchmark statistic in milliseconds; the list of all timed iterations if return_mode='all'.

    Raises
    ------
    ValueError
        If an unknown statistic is requested in 'return_mode'.

    '''
    # Error handling:
    if return_mode not in ['median', 'mean', 'all']: raise ValueError(f"Unknown 'return_mode={return_mode}' requested!")

    # Initialization:
    if grad_to_none is None: grad_to_none = []

    def _run(bench_dur):
        '''Function to measure time for calls of fn() within 'bench_dur' time.'''
        tf = t0 = time.perf_counter()
        durs = []
        while tf - t0 <= bench_dur * 1e-3:
            t1 = time.perf_counter()
            fn()
            tf = time.perf_counter()
            durs.append( (tf-t1)*1e3 )
            for t in grad_to_none: t.grad = None    # reset tensor grads to prevent accumulation across runs
        return durs

    # Benchmark:
    _run(warmup)
    durs = _run(rep)

    # Compute output statistics:
    if return_mode == 'all': return durs
    stat = np.median(durs) if return_mode=='median' else np.mean(durs)

    return stat


def do_bench_main(Nb, Nh, Nq, Nk, d, attn_fn, device, dtype, is_causal=True, warmup=25, rep=100, return_mode='median'):
    '''
    Function to benchmark the forward and backward passes of an attention algorithm using Triton do_bench method.

    Parameters
    ----------
    Nb: int
        Batch size.
    Nh: int
        Number of attention heads.
    Nq: int
        Query sequence length.
    Nk: int
        Key/value sequence lengths.
    d: int
        Attention dimension.
    attn_fn: callable
        Implementation of attention with following signature: attn_fn(Q, K, V, is_causal)
    device: str
        Device to benchmark.
    dtype: str
        Computation precision.
    is_causal: bool, optional
        Apply causal mask to attention scores if True. The defaul is True.
    warmup: float, optional
        Duration of warmup iterations in milliseconds before benchmarking. The default is 25.
    rep: float, optional
        Duration of benchmarking iterations in milliseconds. The default is 100.
    return_mode: str, optional
        Benchmarking statistic to report: 'median' or 'mean'. The default is 'median'.

    Returns
    -------
    fwd_ms: tuple of (float, int) or str
        Forward pass (statistic in milliseconds, number of timed iterations). 'oom' in case of CUDA out of memory error.
    bwd_ms: tuple of (float, int) or str
        Backward pass (statistic in milliseconds, number of timed iterations). 'oom' in case of CUDA out of memory error.
    both_ms: tuple of (float, int) or str
        Combined forward and backward pass (statistic in milliseconds, number of timed iterations). 'oom' in case of CUDA out of memory error.

    '''
    # Initialization:
    do_bench = _do_bench_cpu if device == 'cpu' else triton.testing.do_bench
    stat_fn = _STATS[return_mode]
    dtype = DTYPES[dtype]

    def bench_fn(fn, grad_to_none):
        '''Function to time fn() and return (statistic in ms, number of timed iterations).'''
        times = do_bench(fn, grad_to_none=grad_to_none, warmup=warmup, rep=rep, return_mode='all')
        return float(stat_fn(times)), len(times)

    # Generate radom tensors:
    Q = torch.randn((Nb, Nh, Nq, d), device=device, dtype=dtype, requires_grad=True)    # training forward
    K = torch.randn((Nb, Nh, Nk, d), device=device, dtype=dtype, requires_grad=True)    # training forward
    V = torch.randn((Nb, Nh, Nk, d), device=device, dtype=dtype, requires_grad=True)    # training forward
    dO = torch.randn((Nb, Nh, Nq, d), device=device, dtype=dtype)

    # Forward pass:
    try:
        fwd_ms = bench_fn(lambda: attn_fn(Q, K, V, is_causal), grad_to_none=None)
    except torch.cuda.OutOfMemoryError:
        fwd_ms = 'oom'
    if device == 'cuda': torch.cuda.empty_cache()       #  free GPU memory

    # Backward pass:
    O = None
    try:
        O = attn_fn(Q, K, V, is_causal)
        bwd_ms = bench_fn(lambda: O.backward(dO, retain_graph=True), grad_to_none=[Q, K, V])
    except torch.cuda.OutOfMemoryError:
        bwd_ms = 'oom'
    del O                                               # release the graph
    if device == 'cuda': torch.cuda.empty_cache()       #  free GPU memory

    # Combined forward and backward pass:
    try:
        both_ms = bench_fn(lambda: attn_fn(Q, K, V, is_causal).backward(dO), grad_to_none=[Q, K, V])
    except torch.cuda.OutOfMemoryError:
        both_ms = 'oom'
    if device == 'cuda': torch.cuda.empty_cache()       #  free GPU memory

    return fwd_ms, bwd_ms, both_ms


def _run_sweep(cfg):
    '''
    Function to benchmark the Triton implementation and every PyTorch baseline over the cartesian product of dtypes, head dims, and sequence lengths.

    Parameters
    ----------
    cfg: dict
        Sweep configuration (see the main call for the keys).

    Returns
    -------
    rows: list of dict
        One row per (dtype, d, N) with keys 'dtype', 'd', 'N', 'triton', and one per baseline in _TORCH_BASELINES; each implementation maps to (fwd_ms, bwd_ms, both_ms).

    '''
    # Initialization:
    attn_fn_triton = lambda Q, K, V, is_causal: FlashAttention2Triton.apply(Q, K, V, is_causal, cfg['Bq'], cfg['Bk'])
    attn_fn_torch = lambda Q, K, V, is_causal: sdpa(Q, K, V, attn_mask=None, is_causal=is_causal)
    impls = {'triton': (attn_fn_triton, contextlib.nullcontext)}
    impls.update({name: (attn_fn_torch, ctx) for name, (ctx, _) in _TORCH_BASELINES.items()})
    all_oom = ('oom',) * len(_PASSES)
    skip = set()        # (impl, dtype, d) that ran out of memory at a smaller N: larger N only needs more memory
    rows = []

    # Sweep:
    for dtype in cfg['dtypes']:
        for d in cfg['d_heads']:
            for N in cfg['seq_lens']:
                row = {'dtype': dtype, 'd': d, 'N': N}
                for name, (attn_fn, ctx) in impls.items():
                    if (name, dtype, d) in skip:
                        row[name] = all_oom
                        continue
                    with ctx():
                        row[name] = do_bench_main(cfg['Nb'], cfg['Nh'], N, N, d, attn_fn, cfg['device'], dtype, cfg['is_causal'], warmup=cfg['warmup'], rep=cfg['rep'], return_mode=cfg['return_mode'])
                    if row[name] == all_oom: skip.add((name, dtype, d))
                rows.append(row)
                print(f"{dtype} d={d} N={N} (fwd+bwd ms): " + ', '.join(f"{name} {_fmt(row[name][-1])}" for name in impls))

    return rows


#%% Reporting:

def _fmt(x):
    '''Function to format a benchmark entry: (ms, n) as "ms (n=...)", anything else (e.g. 'oom') as is.'''
    return f'{x[0]:.3f} (n={x[1]})' if isinstance(x, tuple) else str(x)


def _format_table(rows, baseline):
    '''
    Function to format the Triton vs. one PyTorch baseline comparison as a markdown table.

    Parameters
    ----------
    rows: list of dict
        Output of _run_sweep().
    baseline: str
        Key of the PyTorch baseline in _TORCH_BASELINES.

    Returns
    -------
    table: str
        Markdown table; speedup = baseline / Triton time for the combined forward and backward pass.

    '''
    header = ['dtype', 'd', 'N'] + [f'{p} {impl}' for p in _PASSES for impl in ('triton', 'torch')] + ['speedup (torch/triton, fwd+bwd)']
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for row in rows:
        ours, theirs = row['triton'], row[baseline]
        cells = [row['dtype'], str(row['d']), str(row['N'])]
        for i in range(len(_PASSES)): cells += [_fmt(ours[i]), _fmt(theirs[i])]
        both_valid = isinstance(ours[-1], tuple) and isinstance(theirs[-1], tuple)
        cells.append(f'{theirs[-1][0] / ours[-1][0]:.2f}x' if both_valid else '-')
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def _provenance(cfg):
    '''Function to describe where and how the benchmarks ran, as markdown lines.'''
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True, check=True).stdout.strip()
        commit += ' (uncommitted changes)' if dirty else ''
    except (OSError, subprocess.CalledProcessError):
        commit = 'unknown'
    device_name = torch.cuda.get_device_name() if cfg['device'] == 'cuda' else 'CPU (Triton interpreter; timings are not meaningful)'
    return [
        '# FlashAttention-2 benchmarks',
        '',
        f"- Date: {datetime.date.today().isoformat()}",
        f"- Device: {device_name}",
        f"- Versions: torch {torch.__version__}, triton {triton.__version__}; commit {commit}",
        f"- Setup: batch {cfg['Nb']}, heads {cfg['Nh']}, causal {cfg['is_causal']}, Triton tiles Bq={cfg['Bq']}, Bk={cfg['Bk']}; training-mode forward (inputs require grad)",
        f"- Timing: {cfg['return_mode']} in ms (n = timed iterations), warmup {cfg['warmup']} ms, rep {cfg['rep']} ms; 'oom' = out of memory",
    ]

#%% Main call:

if __name__ == '__main__':

    # Configuration (CPU: tiny sweep to check the plumbing under the Triton interpreter):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    on_gpu = device == 'cuda'
    cfg = {
        'device': device,
        'Nb': 1, 'Nh': 1, 'is_causal': True,                                # per handout
        'Bq': 16, 'Bk': 16,
        'dtypes': ['bf16', 'fp32'] if on_gpu else ['fp32'],                 # per handout
        'd_heads': [16, 32, 64, 128] if on_gpu else [16, 32],               # per handout: powers of 2 from 16 to 128
        'seq_lens': [2**i for i in range(7, 17)] if on_gpu else [128, 256], # per handout: powers of 2 from 128 to 65536
        'warmup': 100 if on_gpu else 25, 'rep': 1000 if on_gpu else 100,    # ms; GPU: enough samples at large N
        'return_mode': 'median',
    }

    # Benchmark:
    rows = _run_sweep(cfg)

    # Report: one table per PyTorch baseline, printed and saved:
    report = _provenance(cfg)
    for baseline, (_, description) in _TORCH_BASELINES.items():
        table = _format_table(rows, baseline)
        print(f"\nTriton vs. {description}:\n{table}")
        report += ['', f'## Triton FlashAttention-2 vs. {description}', '', table]
    out_path = Path(__file__).resolve().parents[1] / 'results' / f'flash_benchmarking_{device}.md'
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text('\n'.join(report) + '\n')
    print(f"\nSaved to {out_path}")
