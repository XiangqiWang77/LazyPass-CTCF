"""Predict CTCF alternate/reference natural log read ratios for a reference FASTA."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

from lazypass.constants import BASES
from lazypass.readout import Readout, summarize


def sequence(path):
    lines = [s.strip() for s in Path(path).read_text().splitlines() if s.strip()]
    if len(lines)<2 or not lines[0].startswith('>') or any('>' in s for s in lines[1:]):
        raise ValueError('Supply a single FASTA record')
    seq = ''.join(lines[1:]).upper()
    if set(seq) - set(BASES):
        raise ValueError('Use only A, C, G and T in the reference')
    return seq


def tiles(length):
    """Yield input start and half-open output region, assigning overlaps to the closest center."""
    if length < 510:
        raise ValueError('GPU input needs at least 510 bases, including flanking sequence')
    starts = list(range(0, length-509, 256))
    if starts[-1] != length-510:
        starts.append(length-510)
    edges = [0] + [(a+b+510)//2 for a,b in zip(starts,starts[1:])] + [length]
    return list(zip(starts, edges, edges[1:]))


def gpu_features(seq, batch):
    windows = tiles(len(seq))
    import torch
    from .scan import Scanner, ids
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        scanner = Scanner()
        for j in range(0,len(windows),batch):
            group = windows[j:j+batch]
            x = ids(scanner.tok, [seq[k:k+510] for k,_,_ in group])
            f = scanner.reference(x).cpu().numpy()
            for h,(k,a,b) in zip(f,group):
                yield a,b,h[a-k:b-k]


def scores(seq, features=None, batch=32, save_features=None):
    head = Readout.load()
    if features is not None:
        if save_features is not None:
            raise ValueError('Choose either stored or newly generated features')
        return head.scan(seq,features)
    if batch<=0:
        raise ValueError('Batch size must be a positive integer')
    result = np.empty((len(seq),4))
    if save_features is not None:
        saved = np.lib.format.open_memmap(save_features, mode='w+',dtype=np.float32,
                                           shape=(len(seq),1024))
    for a,b,h in gpu_features(seq,batch):
        result[a:b] = head.scan(seq[a:b],h)
        if save_features is not None:
            saved[a:b] = h
    if save_features is not None:
        saved.flush()
    return result


def write_tsv(ref, predictions, handle):
    print('position\tref\talt\tlog_alt_over_ref',file=handle)
    for pos,(base,row) in enumerate(zip(ref,predictions),1):
        for alt,value in zip(BASES,row):
            if base != alt:
                print(f'{pos}\t{base}\t{alt}\t{value:.10g}',file=handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fasta',type=Path, help='one A/C/G/T sequence')
    mode.add_argument('--synthetic',action='store_true', help='CPU format check with generated features')
    parser.add_argument('--features',type=Path,help='matching NumPy array with shape (length,1024)')
    parser.add_argument('--save-features',type=Path,help='save encoder output as a NumPy array')
    parser.add_argument('--batch',type=int,default=32,help='windows per GPU batch')
    parser.add_argument('--out',type=Path,help='write a TSV file, default is stdout')
    args = parser.parse_args(argv)
    paths = [x.resolve() for x in [args.fasta,args.features,args.save_features,args.out] if x]
    if len(set(paths))!=len(paths):
        parser.error('Use distinct paths for all inputs and outputs')
    if args.batch <= 0:
        parser.error('Use a positive batch size')
    if args.synthetic and (args.features or args.save_features):
        parser.error('Use --fasta with stored or exported features')
    if args.features and args.save_features:
        parser.error('Choose either --features or --save-features')
    for output in [args.save_features,args.out]:
        if output and output.exists():
            parser.error(f'Output already exists at {output}')
    try:
        if args.synthetic:
            rng = np.random.default_rng(42)
            seq = ''.join(rng.choice(BASES,510))
            h = summarize(rng.standard_normal((510,512)))
            print('Format check only. Both DNA and features are synthetic.',file=sys.stderr)
        else:
            seq = sequence(args.fasta)
            h = np.load(args.features,allow_pickle=False) if args.features else None
            if h is None:
                tiles(len(seq))
        result = scores(seq,h,args.batch,args.save_features)
        if args.out:
            with args.out.open('x',newline='') as f:
                write_tsv(seq,result,f)
        else:
            write_tsv(seq,result,sys.stdout)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
