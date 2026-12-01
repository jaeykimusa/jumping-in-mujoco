"""Encode matched feedforward-only and closed-loop runs as a side-by-side GIF."""
import os
import sys
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from render_jump import font

ROOT=Path(__file__).resolve().parent
def main():
    m=mj.MjModel.from_xml_path(str(ROOT/'model/scene.xml'));d=mj.MjData(m)
    logs=[np.load(ROOT/'data'/f'{name}.npz')['qpos_mj'] for name in ['open','pd']]
    cam=mj.MjvCamera();cam.azimuth=103;cam.elevation=-9;cam.distance=1.96;cam.lookat[:]=[.215,0,.339]
    w,h=420,262
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{2*w}x{h+83}','-r','15','-i','-','-filter_complex',
        'split[a][b];[a]palettegen=max_colors=180:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle','-loop','0',str(ROOT/'Go2_Controller_Comparison.gif')],stdin=subprocess.PIPE)
    with mj.Renderer(m,h,w) as render:
        for t in np.linspace(0,1.62,98):
            frame=Image.new('RGB',(2*w,h+83),'#132d39');g=ImageDraw.Draw(frame)
            for i,log in enumerate(logs):
                d.qpos[:]=log[round(t*1000)];mj.mj_forward(m,d);render.update_scene(d,camera=cam)
                frame.paste(Image.fromarray(render.render()),(i*w,43))
                g.text((i*w+12,9),['Feedforward only','Feedforward + PD'][i],font=font(21,True),fill=['#ffca9d','#a6e7df'][i])
            g.text((12,h+51),f'{t:.3f} s   |   Same 0.45 m target',font=font(16),fill='white')
            g.text((2*w-12,h+51),'MuJoCo   ·   0.25× speed',anchor='ra',font=font(16),fill='white')
            proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait(): raise RuntimeError('ffmpeg encoding failed')
if __name__=='__main__':main()
