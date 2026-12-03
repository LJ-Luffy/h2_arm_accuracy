#!/usr/bin/env python3
"""Watch the closed-loop arm interactively, or render a headless MP4/PNG."""
import argparse
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['demo','rp','calib','ap','all'],default='demo')
    p.add_argument('--speed',type=float,default=1.)
    p.add_argument('--loop',action='store_true')
    p.add_argument('--record',type=Path)
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--duration',type=float,help='Maximum simulated seconds (also bounds loop recording)')
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--width',type=int,default=1600)
    p.add_argument('--height',type=int,default=1000)
    p.add_argument('--repeats',type=int,default=20)
    a=p.parse_args()
    if a.record or a.snapshot: os.environ.setdefault('MUJOCO_GL','egl')
    elif not os.environ.get('DISPLAY'): p.error('Interactive mode needs DISPLAY; use --snapshot or --record for headless rendering')
    from h2_sim.viewer import run
    try:run(**vars(a))
    except (ValueError,FileNotFoundError) as e:p.error(str(e))
    except KeyboardInterrupt: print("Viewer stopped.")

if __name__=='__main__':main()
