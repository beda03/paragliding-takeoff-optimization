"""Figure: two frames of a take-off video with the windsock enlarged (how the data rows are read).

Reads the two screenshots in the project folder and writes ../figures/0_video_frames.png.
Usage: python3 video_frame_figure.py
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
SHOTS = ['Screenshot 2026-12-12 at 12.43.28.png', 'Screenshot 2026-12-12 at 12.43.29.png']
VIDEO_BOX = (1104, 76, 2316, 2223)                 # the video inside the player window, px
SOCK = [(2079, 1458), (1607, 1405)]                 # windsock centre in each screenshot, px
TITLES = ['(a) Start: wing rising', '(b) Run: wing overhead']
INK, MUTED, ACCENT = '#1f1f1f', '#5f5f5f', '#d9480f'

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 7.5})
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.75), gridspec_kw=dict(height_ratios=[1.95, 1.0]))
CROP_Y = (0.02, 0.80)                               # keep the wing and the pilot, drop the near ground
for col, (name, (sx, sy), title) in enumerate(zip(SHOTS, SOCK, TITLES)):
    ax, ins = axes[0, col], axes[1, col]
    im = Image.open(os.path.join(ROOT, name)).convert('RGB')
    x0, y0, x1, y1 = VIDEO_BOX
    ya, yb = int(y0 + CROP_Y[0]*(y1 - y0)), int(y0 + CROP_Y[1]*(y1 - y0))
    ax.imshow(im.crop((x0, ya, x1, yb)))
    ax.set_title(title, fontsize=7.5, color=INK, pad=3)
    hw, hh = 150, 100
    bx, by = sx - x0 - hw, sy - ya - hh
    ax.add_patch(Rectangle((bx, by), 2*hw, 2*hh, fill=False, ec=ACCENT, lw=1.0))
    ins.imshow(im.crop((sx - hw, sy - hh, sx + hw, sy + hh)))
    ins.set_title('windsock (orange box), enlarged', fontsize=7, color=MUTED, pad=2)
    for a, c in ((ax, '#bdbdbd'), (ins, ACCENT)):
        a.set_xticks([]); a.set_yticks([])
        for s_ in a.spines.values():
            s_.set_color(c); s_.set_linewidth(0.6 if a is ax else 1.0)
fig.text(0.5, 0.008, 'Sock about 70\u00b0 from vertical \u2192 medium wind, about 5\u20137 m/s',
         ha='center', va='bottom', fontsize=7, color=MUTED)
fig.subplots_adjust(left=0.01, right=0.99, top=0.955, bottom=0.05, wspace=0.04, hspace=0.12)
os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
out = os.path.join(ROOT, 'figures', '0_video_frames.png')
fig.savefig(out, dpi=300)
print('wrote', out)
