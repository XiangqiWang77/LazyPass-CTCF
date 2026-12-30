"""Read only the ADASTRA 6.1 CTCF member (Zenodo, 14174114)."""
from hashlib import sha256
import io
import json
import struct
from urllib.request import Request, urlopen
import zipfile
import zlib

import pandas as pd
from .data import ABC, CACHE, OUT, TEST, distance_to, finish, reference_windows

URL = 'https://zenodo.org/records/14174114/files/ADASTRA.v.6.1.Mabel.zip?download=1'
MEMBER = 'TF/CTCF_HUMAN.tsv'
SHA = '437c67e3d91e81ff81101fd4ea61847227e341f58b05beb270a9d68007941bf3'


def chunk(offset):
    req = Request(URL, headers={'Range':'bytes='+offset})
    with urlopen(req,timeout=180) as r:
        if r.status!=206:
            raise ValueError('Range not available. Place the extracted TF/CTCF_HUMAN.tsv in paper/cache/ctcf.')
        size = int(r.headers['Content-Range'].split('/')[-1])
        return r.read(),size


def fetch():
    target = CACHE/'CTCF_HUMAN.tsv'
    if not target.exists():
        tail,size = chunk('-850000')
        with zipfile.ZipFile(io.BytesIO(tail)) as f:
            info = f.getinfo(MEMBER)
        begin = size - len(tail) + info.header_offset
        raw,_ = chunk(f'{begin}-{begin+info.compress_size+4095}')
        a,b = struct.unpack_from('<HH',raw,26)
        j = 30+a+b
        assert raw[:4]==b'PK\x03\x04' and raw[30:30+a].decode()==MEMBER
        buf = zlib.decompress(raw[j:j+info.compress_size],-15)
        assert len(buf)==info.file_size and zlib.crc32(buf)==info.CRC
        assert sha256(buf).hexdigest()==SHA
        target.write_bytes(buf)
    if sha256(target.read_bytes()).hexdigest()!=SHA:
        raise ValueError('ADASTRA CTCF file checksum mismatch')
    return target


def main():
    x = pd.read_csv(fetch(),sep='\t',usecols=['#chr','start','ref','alt','total_cover',
                    'mean_BAD','n_aggregated','fdrp_bh_ref','fdrp_bh_alt','repeat_type'])
    x = x.rename(columns={'#chr':'chrom','start':'pos0'})
    info = {'all':len(x)}
    x = x[x.chrom.isin(TEST)].copy()
    info['test_chromosomes']=len(x)
    x = x[~x.duplicated(['chrom','pos0'],keep=False) & x.ref.isin(list(ABC)) &
          x.alt.isin(list(ABC)) & x.ref.ne(x.alt) & x.total_cover.ge(10)].copy()
    info['biallelic_depth']=len(x)
    counts = pd.read_parquet(CACHE/'counts.parquet',columns=['chrom','pos0','seq_ref'])
    x = reference_windows(x[distance_to(counts,x)>=510])
    x = x[~x.seq_ref.isin(counts.seq_ref)].copy()
    x['split'] = 'adastra'
    x = finish(x)
    assert x[['fdrp_bh_ref','fdrp_bh_alt']].notna().all().all()
    info['no_overlap_verified']=len(x)
    print(info)
    x.to_parquet(CACHE/'calls.parquet',index=False)
    (OUT/'calls_curation.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
