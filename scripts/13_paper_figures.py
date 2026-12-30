"""Build LazyPass manuscript plates and typeset table rows from aggregate data."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.readout import graphics, tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('items',nargs='*',help='Figure names and/or tables. Defaults to all.')
    names = {f.__name__:f for f in graphics.FIGURES}
    names['tables'] = tables.main
    items = p.parse_args().items or list(names)
    if set(items)-set(names):
        p.error('Choose from '+', '.join(names))
    for name in items:
        names[name]()


if __name__=='__main__':
    main()
