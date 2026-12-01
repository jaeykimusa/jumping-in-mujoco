"""Render the integrated MuJoCo trajectory with the Go2 visual meshes in model/assets."""
import os
import sys
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import subprocess
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parent
F=ROOT/'figs'
F.mkdir(exist_ok=True)
W,H=960,420
def font(size,bold=False):
    filename='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for candidate in (filename, 'arialbd.ttf' if bold else 'arial.ttf'):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
def main():
    r=np.load(ROOT/'data/pd.npz')
    m=mj.MjModel.from_xml_path(str(ROOT/'model/scene.xml'))
    d=mj.MjData(m)
    m.vis.global_.offwidth=W
    m.vis.global_.offheight=H
    cam=mj.MjvCamera()
    cam.lookat[:]=[.207,0,.232]
    cam.azimuth=103
    cam.elevation=-11
    cam.distance=1.40
    with mj.Renderer(m,H,W) as renderer:
        def shot(t):
            i=int(np.argmin(abs(r['t']-t)))
            d.qpos[:]=r['qpos_mj'][i]
            mj.mj_forward(m,d)
            renderer.update_scene(d,camera=cam)
            return Image.fromarray(renderer.render())
        # Each tile keeps the same camera scale and origin.
        grid=Image.new('RGB',(1440,2*260),'white')
        compact=[(0.,'Initial stance'),(.51,'Rear-leg push-off'),(.665,'Flight'),(.81,'Landing')]
        for i,(t,lab) in enumerate(compact):
            im=shot(t).resize((720,315),Image.Resampling.LANCZOS).crop((0,32,720,256))
            x=(i%2)*720;y=(i//2)*260
            grid.paste(im,(x,y))
            g=ImageDraw.Draw(grid)
            g.text((x+10,y+226),f'{lab}   {t:.3f} s',font=font(21,True),fill='#1b3846')
        grid.save(F/'jump_stills.jpg',quality=94)
        shot(.665).save(F/'flight.jpg',quality=96)
        outfile=ROOT/'go2_forward_jump.mp4'
        proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{W}x{H+120}','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(outfile)],stdin=subprocess.PIPE)
        for t in np.linspace(0, 1.62, round(1.62*4*30)+1):
            img=Image.new('RGB',(W,H+120),'#132d39')
            img.paste(shot(t),(0,66))
            draw=ImageDraw.Draw(img)
            draw.text((26,13),'Go2 forward jump',font=font(30,True),fill='white')
            draw.text((W-26,22),'MuJoCo  /  feedforward + PD',anchor='ra',font=font(18),fill='#b2dfd6')
            stage='Four-foot stance' if t<.44 else 'Rear-leg push-off' if t<.543 else 'Flight' if t<.789 else 'Landing' if t<1.22 else 'Final hold'
            draw.text((26,H+80),f'{stage}   |   {t:0.3f} s',font=font(20),fill='white')
            draw.text((W-26,H+82),f'0.45 m target   ·   0.25× speed',anchor='ra',font=font(17),fill='#c8d9e1')
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('ffmpeg encode failed')
if __name__=='__main__': main()
