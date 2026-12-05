#!/usr/bin/env python3
"""打开 MuJoCo 窗口看闭环动作，也可离屏录制 MP4 或保存 PNG。"""
import argparse
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', help='选择控制配置中的档位')
    p.add_argument('--stage',choices=['demo','rp','calib','ap','all'],default='demo')
    p.add_argument('--speed',type=float,default=1.)
    p.add_argument('--loop',action='store_true')
    p.add_argument('--record',type=Path)
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--duration',type=float,help='播放时长上限，单位为模拟秒')
    p.add_argument('--fps',type=int,default=30)
    p.add_argument('--width',type=int,default=1600)
    p.add_argument('--height',type=int,default=1000)
    p.add_argument('--repeats',type=int,default=20)
    a=p.parse_args()
    if a.record or a.snapshot: os.environ.setdefault('MUJOCO_GL','egl')
    elif not os.environ.get('DISPLAY'): p.error('弹窗需要 DISPLAY；离屏时请用 --snapshot 或 --record')
    from h2_sim.viewer import run
    try:run(**vars(a))
    except (ValueError,FileNotFoundError) as e:p.error(str(e))
    except KeyboardInterrupt: print("Viewer stopped.")

if __name__=='__main__':main()
