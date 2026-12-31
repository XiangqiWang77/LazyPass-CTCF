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


def _context_window(head, seq, h, tile):
    """Score retained positions with their complete 510-base sequence context."""
    from lazypass.context import codes, map_terms, window_state
    k,a,b = tile
    window = seq[k:k+510]
    region = slice(a-k,b-k)
    v,t,c = map_terms(window,head.matrices)
    y = head.evaluate(window_state(h), v[region],t[region],c[region])
    y[np.arange(b-a),codes(seq[a:b])] = 0.
    return y


def scores(seq, features=None, batch=32, save_features=None, context=False):
    if context:
        from lazypass.context import CTContext
        head = CTContext.load()
    else:
        head = Readout.load()
    if features is not None:
        if save_features is not None:
            raise ValueError('Choose either stored or newly generated features')
        if context and len(seq)>510:
            if len(features)!=len(seq):
                raise ValueError('Sequence and feature lengths must match')
            return np.vstack([_context_window(head,seq,features[a:b],(k,a,b))
                              for k,a,b in tiles(len(seq))])
        return head.scan(seq,features)
    if batch<=0:
        raise ValueError('Batch size must be a positive integer')
    result = np.empty((len(seq),4))
    if save_features is not None:
        saved = np.lib.format.open_memmap(save_features, mode='w+',dtype=np.float32,
                                           shape=(len(seq),1024))
    windows = iter(tiles(len(seq))) if context else None
    for a,b,h in gpu_features(seq,batch):
        if context:
            tile = next(windows)
            if tile[1:] != (a,b):
                raise ValueError('Mismatched retained region')
            result[a:b] = _context_window(head,seq,h,tile)
        else:
            result[a:b] = head.scan(seq[a:b],h)
        if save_features is not None:
            saved[a:b] = h
    if save_features is not None:
        saved.flush()
    return result


def annotations(seq):
    """H11 control score and run lengths in the same sequence tiles as the predictor."""
    import json
    from lazypass import PROJECT_ROOT
    from lazypass.context import CTContext, codes, all_runs, log_mass
    model = CTContext.load()
    h11 = model.matrices['H11']
    if len(seq)<len(h11):
        raise ValueError('The H11 annotation needs at least 19 bases')
    source = PROJECT_ROOT/'results_summary'/'ctcf'/'motif_fits.json'
    scale, floor, gap = json.loads(source.read_text())['H11_100_cap']
    # This is the independently fitted H11 control from Supplementary Section S5.
    # The readout still uses its own six contrasts.
    def activity(v):
        return scale*(np.logaddexp(0.,v-floor)-np.logaddexp(0.,v-floor-gap))
    windows = tiles(len(seq)) if len(seq)>510 else [(0,0,len(seq))]
    effect = np.empty((len(seq),4))
    runs = np.empty((len(seq),4),int)
    for k,a,b in windows:
        x = codes(seq[k:k+510])
        f = activity(log_mass(x,h11))
        effect[a:b] = (f-f[np.arange(len(x)),x,None])[a-k:b-k]
        runs[a:b] = all_runs(x)[a-k:b-k]
    return effect,runs


def write_tsv(ref, predictions, handle, *, annotate=False):
    suffix = '\th11_change\tref_run\talt_run' if annotate else ''
    if annotate:
        effect,runs = annotations(ref)
    print('position\tref\talt\tlog_alt_over_ref'+suffix,file=handle)
    for i,(base,row) in enumerate(zip(ref,predictions)):
        for j,(alt,value) in enumerate(zip(BASES,row)):
            if base != alt:
                line = f'{i+1}\t{base}\t{alt}\t{value:.10g}'
                if annotate:
                    line += f'\t{effect[i,j]:.10g}\t{runs[i,BASES.index(base)]}\t{runs[i,j]}'
                print(line,file=handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--fasta',type=Path, help='one A/C/G/T sequence')
    mode.add_argument('--synthetic',action='store_true', help='CPU format check with generated features')
    parser.add_argument('--features',type=Path,help='matching NumPy array with shape (length,1024)')
    parser.add_argument('--save-features',type=Path,help='save encoder output as a NumPy array')
    parser.add_argument('--context',action='store_true',help='use the CTCF motif and run terms with the frozen model')
    parser.add_argument('--annotate',action='store_true',
                        help='include the H11 motif change and run lengths on both alleles')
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
            if args.annotate and len(seq)<19:
                parser.error('The H11 annotation needs at least 19 bases')
            h = np.load(args.features,allow_pickle=False) if args.features else None
            if h is None:
                tiles(len(seq))
        result = scores(seq,h,args.batch,args.save_features,context=args.context)
        if args.out:
            with args.out.open('x',newline='') as f:
                write_tsv(seq,result,f,annotate=args.annotate)
        else:
            write_tsv(seq,result,sys.stdout,annotate=args.annotate)
    except (OSError,ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
