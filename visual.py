import sys
sys.path.insert(0, '/usr/lib/python3.14/site-packages')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as MplCircle, FancyBboxPatch
import matplotlib.patches as mpatches
import numpy as np
import math

X = 10000
log2X = math.log2(X)
log2_3 = math.log2(3)

n = 60
Wcells = 2 * n + 1
Hcells = 2 * n + 1
cell = 46
margin_left = 120
margin_top = 180
margin_right = 60
margin_bottom = 90
img_w = margin_left + Wcells * cell + margin_right
img_h = margin_top + Hcells * cell + margin_bottom
DPI_GRID = 150

circle_size_px = 2600
circle_dpi = 150

anchor_steps = [0, 3, 6, 9]
anchor_rgbs_01 = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.5, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 0.5, 0.0],
])
anchor_names = [
    'G(0): 1 (green)',
    'G(3): blue',
    'G(6): \u221a2 (magenta)',
    'G(9): orange',
]
anchor_rgbs_255 = np.array([
    [0, 255, 0],
    [0, 127, 255],
    [255, 0, 255],
    [255, 128, 0],
])

# Musical reference points (fractional log2 within octave [0,1))
D1 = 0.0
first = log2_3 - 1.5          # 3*sqrt(2)/4
D4 = 2.0 - log2_3             # 4/3
D2 = 0.5                      # sqrt(2)
D5 = log2_3 - 1.0             # 3/2
last = 2.5 - log2_3           # 4*sqrt(2)/3
D3 = 0.25                     # sqrt(sqrt(2))
G_mid = D2 + D3               # sqrt(2)*sqrt(sqrt(2)) = 2^(3/4) = 0.75


def blue_activation(f):
    if f < first:
        return 1.0 - (5.0/6.0) / first * f
    elif f < D4:
        return 1.0/6.0 + (2.0/3.0) / (D4 - first) * (f - first)
    elif f < D2:
        return 5.0/6.0 + (-5.0/6.0) / (D2 - D4) * (f - D4)
    elif f < D5:
        return (11.0/12.0) / (D5 - D2) * (f - D2)
    elif f < last:
        return 11.0/12.0 + (-5.0/6.0) / (last - D5) * (f - D5)
    else:
        return 1.0/12.0 + (11.0/12.0) / (1.0 - last) * (f - last)


def red_activation(f):
    return blue_activation((f - 0.5) % 1.0)


def green_activation(f):
    if D3 <= f < G_mid:
        return 1.0 - (f - D3) / (G_mid - D3)
    elif f < D3:
        return (f + 1.0 - G_mid) / (D3 + 1.0 - G_mid)
    else:
        return (f - G_mid) / (D3 + 1.0 - G_mid)


def real_number_color(value):
    """Return (r,g,b) activation for any positive real number."""
    f = math.log2(value)
    f = f - math.floor(f)
    return (red_activation(f), green_activation(f), blue_activation(f))


def circle_step_color(step):
    """Color for a circle-of-fifths step 0-11, linear blend between anchors at 0,3,6,9.
    Returns (r,g,b) in 0-1."""
    s = step % 12
    extended = np.array([0, 3, 6, 9, 12])
    extended_colors = np.vstack([anchor_rgbs_01, anchor_rgbs_01[0:1]])
    for i in range(4):
        a0, a1 = extended[i], extended[i + 1]
        if a0 <= s <= a1:
            t = (s - a0) / float(a1 - a0)
            return tuple(extended_colors[i] + t * (extended_colors[i + 1] - extended_colors[i]))
    return (0.5, 0.5, 0.5)


def grid_color(L, x):
    if L <= -log2X:
        return (0.0, 0.0, 0.0)
    if L >= log2X:
        return (1.0, 1.0, 1.0)
    r, g, b = real_number_color(2 ** L)
    if L < 0:
        t = (L + log2X) / log2X
        return (r * t, g * t, b * t)
    else:
        t = L / log2X
        return (r + (1.0 - r) * t, g + (1.0 - g) * t, b + (1.0 - b) * t)


def text_color_01(fill):
    lum = 0.2126 * fill[0] + 0.7152 * fill[1] + 0.0722 * fill[2]
    return (0.0, 0.0, 0.0) if lum > 0.6 else (1.0, 1.0, 1.0)


def exact_label(x, y):
    L = x * log2_3 + y
    if L > log2X:
        return 'inf'
    if L < -log2X:
        return '0'
    num = (2 ** max(y, 0)) * (3 ** max(x, 0))
    den = (2 ** max(-y, 0)) * (3 ** max(-x, 0))
    if den == 1:
        return str(num)
    if num == 1:
        return f'1/{den}'
    return f'{num}/{den}'


def label_fontsize(label):
    """Pick a fontsize that fits in the grid cell (46 px wide, ~40 px usable)."""
    L = len(label)
    if L <= 3:
        return 9
    if L <= 5:
        return 8
    if L <= 7:
        return 7
    return 6


def generate_circle_of_fifths():
    """Return list of (pos, x, y, L, label) clockwise, plus list of ccw equivalents."""
    cw = []
    n_val = 1.0
    for i in range(12):
        L = math.log2(n_val)
        x = i
        y = -int(i * log2_3)
        label = exact_label(x, y)
        cw.append((i, x, y, L, label))
        n_val = n_val * 3.0 / 2.0
        while n_val > 2.0:
            n_val = n_val / 2.0

    ccw = []
    n_val = 1.0
    for i in range(12):
        n_val = n_val * 2.0 / 3.0
        while n_val < 1.0:
            n_val = n_val * 2.0
        L = math.log2(n_val)
        x = -i - 1
        y = int(math.ceil((i + 1) * log2_3))
        label = exact_label(x, y)
        ccw.append((i, x, y, L, label))
    ccw.reverse()

    return cw, ccw


def draw_octave_circle(filename):
    cw, ccw = generate_circle_of_fifths()

    fig_w = circle_size_px / circle_dpi
    fig_h = circle_size_px / circle_dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=circle_dpi, facecolor='#FAFAFA')
    ax.set_xlim(0, circle_size_px)
    ax.set_ylim(circle_size_px, 0)
    ax.set_aspect('equal')
    ax.axis('off')

    cx = circle_size_px // 2
    cy = circle_size_px // 2 + 20
    radius = 840
    node_r = 92

    ax.text(160, 40, 'Circle of fifths: 12 Pythagorean values inside one octave [1, 2]',
            fontsize=16, fontweight='bold', color='black', fontfamily='sans-serif')
    ax.text(160, 100, '1 at top, \u221a2 at bottom  |  clockwise: \u00d73/2  |  counterclockwise: \u00d72/3',
            fontsize=12, color='black', fontfamily='sans-serif')
    ax.text(160, 130, 'R/G/B activations by log\u2082 proximity to D1/D2/D3  |  tick marks at D1, D3, D2',
            fontsize=11, color='#444444', fontfamily='sans-serif')

    outer = MplCircle((cx, cy), radius, fill=False, edgecolor='#5A5A5A', linewidth=4)
    ax.add_patch(outer)
    ghost = MplCircle((cx, cy), radius + 14, fill=False, edgecolor='#D2D2D2', linewidth=2)
    ax.add_patch(ghost)

    tick_refs = [
        (0, 'D1 = 1'),
        (3, 'D3 \u2248 \u221a\u221a2'),
        (6, 'D2 = \u221a2'),
    ]
    for step, label in tick_refs:
        ang = -math.pi / 2 + step * 2 * math.pi / 12
        x1 = cx + (radius - 30) * math.cos(ang)
        y1 = cy + (radius - 30) * math.sin(ang)
        x2 = cx + (radius + 30) * math.cos(ang)
        y2 = cy + (radius + 30) * math.sin(ang)
        idx_ = [0, 3, 6].index(step)
        tick_rgb = anchor_rgbs_01[idx_]
        ax.plot([x1, x2], [y1, y2], color=tick_rgb, linewidth=8, solid_capstyle='round')
        lx = cx + (radius + 90) * math.cos(ang)
        ly = cy + (radius + 90) * math.sin(ang)
        ax.text(lx, ly, label, fontsize=10, ha='center', va='center',
                color='black', fontfamily='sans-serif')

    center_box = FancyBboxPatch((cx - 170, cy - 70), 340, 140,
                                boxstyle='round,pad=0', facecolor='white',
                                edgecolor='#646464', linewidth=2)
    ax.add_patch(center_box)
    ax.text(cx, cy, 'B \u221d \u0394D1\nR \u221d \u0394D2\nG \u221d \u0394D3', fontsize=12, ha='center', va='center',
            color='black', fontfamily='sans-serif')

    for i, x, y, L, label in cw:
        ang = -math.pi / 2 + i * 2 * math.pi / 12
        nx = cx + radius * math.cos(ang)
        ny = cy + radius * math.sin(ang)
        fill = real_number_color(2 ** L)
        ax.plot([cx, nx], [cy, ny], color='#AAAAAA', linewidth=2)

        node = MplCircle((nx, ny), node_r, facecolor=fill, edgecolor='black', linewidth=3)
        ax.add_patch(node)

        tc = text_color_01(fill)
        fs_label = 13 if len(label) <= 3 else (11 if len(label) <= 5 else 9)
        ax.text(nx, ny - 6, label, fontsize=fs_label, ha='center', va='center',
                color=tc, fontweight='bold', fontfamily='sans-serif')

        sub = f'x={x:+d}  y={y:+d}   log\u2082={L:.4f}'
        ax.text(nx, ny + 36, sub, fontsize=9, ha='center', va='center',
                color='black', fontfamily='sans-serif')

    x_table = 80
    y_table = circle_size_px - 510
    table_box = FancyBboxPatch((x_table - 10, y_table - 15), 900, 370,
                               boxstyle='round,pad=0', facecolor='white',
                               edgecolor='#787878', linewidth=2)
    ax.add_patch(table_box)
    ax.text(x_table, y_table, 'Circle-of-fifths values (clockwise then counterclockwise):',
            fontsize=11, fontweight='bold', color='black', fontfamily='sans-serif')
    yy = y_table + 35

    ax.text(x_table + 440, yy - 20, '\u2192', fontsize=14, ha='center', color='black')
    for k, (pos, _, _, Lv, lbl) in enumerate(cw, start=1):
        step_col = real_number_color(2 ** Lv)
        tc = text_color_01(step_col)
        line = f'{k:>2}. pos={pos:<2}  {lbl:<10}  log\u2082={Lv:.6f}'
        ax.text(x_table, yy, line, fontsize=9, color='black', fontfamily='monospace')

        _, _, _, Lc, lblc = ccw[pos]
        linec = f'G(-{(12 - pos) % 12 or 12}) \u2243 G({pos})  {lblc:<10}  log\u2082={Lc:.6f}'
        ax.text(x_table + 460, yy, linec, fontsize=9, color='#555555', fontfamily='monospace')
        yy += 26

    fig.savefig(filename, dpi=circle_dpi, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    return cw


def draw_grid_image(filename, selected_only=False):
    fig_w = img_w / DPI_GRID
    fig_h = img_h / DPI_GRID
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=DPI_GRID, facecolor='white')
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_aspect('equal')
    ax.axis('off')

    title = ('Selected cells: 1 \u2264 value \u2264 2'
             if selected_only else
             'Blue \u221d proximity to octave  |  Red \u221d proximity to midpoint \u221a2  |  Green centred at \u221a\u221a2')
    subtitle = ('Grid: value = 3\u02e3 \u00b7 2\u02b8   x = fifths step,  y = octave shift   '
                'colour: D1/\u0394octave (B) + D2/\u0394mid (R) + D3 (G)  |  brightness by log\u2082 magnitude')
    ax.text(margin_left, 20, title, fontsize=18, fontweight='bold', color='black',
            fontfamily='sans-serif')
    ax.text(margin_left, 100, subtitle, fontsize=11, color='black',
            fontfamily='sans-serif')

    ref_rgb_D1 = real_number_color(2 ** D1)
    ref_rgb_D2 = real_number_color(2 ** D2)
    ref_rgb_D3 = real_number_color(2 ** D3)
    ref_colors = [ref_rgb_D1, ref_rgb_D2, ref_rgb_D3]
    ref_names = [
        'D1 = 1      blue 100%',
        'D2 = \u221a2     red 100%',
        'D3 = \u221a\u221a2   green 100%',
    ]

    lx0, ly0 = margin_left, 140
    box_s = 18
    spacing = 240
    for i, (name, rgb) in enumerate(zip(ref_names, ref_colors)):
        xx = lx0 + i * spacing
        rect = FancyBboxPatch((xx, ly0), box_s, box_s,
                              boxstyle='square,pad=0', facecolor=rgb,
                              edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        ax.text(xx + box_s + 5, ly0 + box_s / 2, name,
                fontsize=8, va='center', color='black', fontfamily='sans-serif')

    selected_count = 0
    for row, y in enumerate(range(n, -n - 1, -1)):
        y0 = margin_top + row * cell
        for col, x in enumerate(range(-n, n + 1)):
            x0 = margin_left + col * cell
            L = x * log2_3 + y
            fill = grid_color(L, x)
            selected = (0 <= L <= 1)
            if selected:
                selected_count += 1

            if selected_only and not selected:
                rect = mpatches.Rectangle((x0, y0), cell, cell,
                                          facecolor='#080808',
                                          edgecolor='#181818', linewidth=1)
                ax.add_patch(rect)
                continue

            edge_color = '#A0A0A0' if not selected_only else '#202020'
            rect = mpatches.Rectangle((x0, y0), cell, cell,
                                      facecolor=fill,
                                      edgecolor=edge_color, linewidth=1)
            ax.add_patch(rect)
            if selected:
                hl_color = 'black' if not selected_only else 'yellow'
                hl = mpatches.Rectangle((x0, y0), cell, cell,
                                        facecolor='none',
                                        edgecolor=hl_color, linewidth=3)
                ax.add_patch(hl)

            label = exact_label(x, y)
            fs = label_fontsize(label)
            tc = text_color_01(fill)
            ax.text(x0 + cell / 2, y0 + cell / 2 - 1, label,
                    fontsize=fs, ha='center', va='center',
                    color=tc, fontfamily='sans-serif')

    axis_color = '#333333' if not selected_only else '#CCCCCC'
    for idx, xv in enumerate(range(-n, n + 1)):
        if xv % 10 == 0:
            cx_tick = margin_left + idx * cell + cell / 2
            ax.text(cx_tick, margin_top + Hcells * cell + 24, str(xv),
                    fontsize=10, ha='center', va='top', color=axis_color,
                    fontfamily='sans-serif')

    for row, yv in enumerate(range(n, -n - 1, -1)):
        if yv % 10 == 0:
            cy_tick = margin_top + row * cell + cell / 2
            ax.text(40, cy_tick, str(yv),
                    fontsize=10, ha='right', va='center', color=axis_color,
                    fontfamily='sans-serif')

    ax.text(img_w // 2, margin_top + Hcells * cell + 60,
            'x  (right = \u00d73  \u2192  clockwise on fifths circle)',
            fontsize=11, ha='center', va='top', color=axis_color,
            fontfamily='sans-serif')
    ax.text(16, margin_top + Hcells * cell // 2, 'y',
            fontsize=11, ha='center', va='center',
            color=axis_color, fontfamily='sans-serif',
            rotation=90)

    fig.savefig(filename, dpi=DPI_GRID, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close(fig)
    return selected_count


selected_count = draw_grid_image('grid_all_cells_labeled_colorwheel_121x121.png', selected_only=False)
draw_grid_image('grid_selected_cells_labeled_colorwheel_121x121.png', selected_only=True)
cw = draw_octave_circle('octave_circle_12_values_colorwheel.png')

print('Created files:')
print(' - grid_all_cells_labeled_colorwheel_121x121.png')
print(' - grid_selected_cells_labeled_colorwheel_121x121.png')
print(' - octave_circle_12_values_colorwheel.png')
print(f'Grid image size: {img_w} x {img_h} pixels')
print(f'Selected cells count in 121x121 window: {selected_count}')
print('\n12 circle-of-fifths values (clockwise):')
for i, (pos, x, y, L, label) in enumerate(cw, start=1):
    print(f'{i:>2}. {label:>12s}   pos={pos}   cell=({x:+d},{y:+d})   log2(value)={L:.6f}')
