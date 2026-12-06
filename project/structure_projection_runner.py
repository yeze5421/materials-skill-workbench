"""Create a structure-level SOAP/PCA map from periodic structure files.

Usage: python structure_projection_runner.py config.json
Config: {"material": "SiC", "groups": [{"name": "MIVS", "path": "train.xyz"}],
         "output_dir": "projection-run"}. Relative paths use the config directory.
"""

import argparse
import csv
import hashlib
from html import escape
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from ase.io import iread
from dscribe.descriptors import SOAP
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

SOAP_OPTIONS = dict(periodic=True, r_cut=5.0, n_max=5, l_max=4, sigma=0.4,
                    average='off', dtype='float64')
KNOWN_STYLES = {
    'MIVS': ('#007E73', 'o', 'circle'), 'ASE': ('#3677B5', 'D', 'diamond'),
    'ASE-rattle': ('#3677B5', 'D', 'diamond'), 'MC-rattle': ('#CF662D', 's', 'square'),
    'pymatgen': ('#8A67AA', '^', 'triangle-up'), '直接 AIMD': ('#9565A4', '^', 'triangle-up'),
    '晶胞形变': ('#B77321', 's', 'square'), 'Si 空位': ('#514F58', 'X', 'x'),
}
PALETTE = ['#276779', '#B1523C', '#96659E', '#427E55', '#735DAD',
           '#866432', '#BD4675', '#536574', '#398FB3', '#67524B']
MARKERS = [('o', 'circle'), ('D', 'diamond'), ('s', 'square'), ('^', 'triangle-up'),
           ('v', 'triangle-down'), ('P', 'cross')]


def named(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} 必须填写。')
    return value.strip()


def load_config(path):
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(config, dict):
        raise ValueError('配置应为 JSON 对象。')
    material = named(config.get('material'), '材料名称')
    entries = config.get('groups')
    if not isinstance(entries, list) or not entries:
        raise ValueError('请至少添加一组方法和结构文件。')
    groups = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('每组需要填写方法名称与文件路径。')
        method = named(entry.get('name'), '方法名称')
        if method in groups:
            raise ValueError(f'方法名称重复：{method}')
        file = (path.parent / named(entry.get('path'), f'{method} 的输入路径')).resolve()
        if not file.is_file():
            raise ValueError(f'{method} 的结构文件不存在：{file}')
        groups[method] = file
    target = (path.parent / named(config.get('output_dir'), '输出目录')).resolve()
    return material, groups, target


def attach_frame_map(path, rows):
    """Use an adjacent frame map only when frame order and source IDs both agree."""
    map_file = path.with_name('frame_map.csv')
    if not map_file.is_file():
        return False
    try:
        with map_file.open(encoding='utf-8-sig', newline='') as fp:
            meta = list(csv.DictReader(fp))
    except (OSError, UnicodeError, csv.Error):
        return False
    if len(meta) != len(rows):
        return False
    for row, item in zip(rows, meta):
        if (item.get('ordered_index') != str(row['frame']) or not row['source_id']
                or row['source_id'] != item.get('source_dir')):
            return False
    for row, item in zip(rows, meta):
        row['original_file_frame'] = item.get('original_file_frame', '')
        row['split'] = item.get('role', '')
    return True


def read_inputs(material, groups):
    rows, features, sources = [], [], []
    species, descriptor = None, None
    for method, path in groups.items():
        method_rows = []
        before = path.stat()
        with path.open('rb') as fp:
            sha256 = hashlib.file_digest(fp, 'sha256').hexdigest()
        try:
            frames = iread(path, index=':', do_not_split_by_at_sign=True)
            for index, atoms in enumerate(frames, 1):
                if (not len(atoms) or not atoms.pbc.all() or atoms.cell.rank != 3
                        or not np.isfinite(atoms.cell.array).all()
                        or not np.isfinite(atoms.positions).all()):
                    raise ValueError('需要非空的三维周期结构、完整晶胞和有限的原子坐标；'
                                     '普通 XYZ 请补充真实晶格与 pbc，再保存为 extxyz。')
                volume = atoms.get_volume()
                if not np.isfinite(volume) or volume <= 0:
                    raise ValueError('晶胞体积必须为正的有限数。')
                symbols = np.asarray(atoms.get_chemical_symbols())
                if species is None:
                    species = sorted(set(symbols))
                    descriptor = SOAP(species=species, **SOAP_OPTIONS)
                if set(symbols) != set(species):
                    raise ValueError(f'元素集合为 {sorted(set(symbols))}，与前面结构的 {species} 不一致。')
                local = descriptor.create(atoms)
                fingerprint = np.concatenate([local[symbols == el].mean(axis=0) for el in species])
                norm = np.linalg.norm(fingerprint)
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError('局部环境指纹包含无效数值。')
                features.append(fingerprint / norm)
                method_rows.append(dict(material=material, method=method, frame=index,
                                        source_id=str(atoms.info.get('source_dir', '')),
                                        original_file_frame='', split='', formula=atoms.get_chemical_formula(),
                                        atoms=len(atoms), volume_per_atom_A3=volume / len(atoms),
                                        source_file=str(path)))
        except Exception as exc:
            raise ValueError(f'{method} | {path} | 第 {len(method_rows)+1} 帧：{exc}') from exc
        if not method_rows:
            raise ValueError(f'{method} 的文件中没有可读取的结构：{path}')
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'运行期间输入文件已变化，请重新运行：{path}')
        matched_map = attach_frame_map(path, method_rows)
        rows.extend(method_rows)
        sources.append(dict(method=method, path=str(path), frames=len(method_rows),
                            sha256=sha256, matched_frame_map=matched_map))
        print(f'已读取 {method}，共 {len(method_rows)} 帧。', flush=True)
    if len(rows) < 2:
        raise ValueError('二维 PCA 至少需要两个结构，可选择多帧文件或再添加一种方法。')
    return rows, np.stack(features), species, sources


def sampled_indices(count, maximum=1000):
    if count <= maximum:
        return np.arange(count)
    return np.sort(np.random.default_rng(0).choice(count, maximum, replace=False))


def group_statistics(features, labels):
    result = {}
    for method in dict.fromkeys(labels):
        mask = labels == method
        members = features[mask]
        idx = sampled_indices(len(members))
        within = pdist(members[idx])
        item = dict(frames=len(members), within_distance_sample_frames=len(idx),
                    median_within_distance=float(np.median(within)) if within.size else None)
        if (~mask).any():
            tree = cKDTree(features[~mask])
            _, neighbor_indices = tree.query(members)
            methods, counts = np.unique(labels[~mask][neighbor_indices], return_counts=True)
            item['nearest_other_method_counts'] = {str(m): int(n) for m, n in zip(methods, counts)}
        result[str(method)] = item
    return result


def project(rows, features):
    if not np.any(np.ptp(features, axis=0)):
        coords = np.zeros((len(rows), 2))
        variance = [None, None]
    else:
        model = PCA(n_components=2, svd_solver='full')
        coords = model.fit_transform(features)
        variance = model.explained_variance_ratio_.tolist()
    for row, (x, y) in zip(rows, coords):
        row.update(PC1=float(x), PC2=float(y))
    idx = sampled_indices(len(rows))
    high, low = pdist(features[idx]), pdist(coords[idx])
    correlation = None
    if len(high) > 1 and np.ptp(high) > 0 and np.ptp(low) > 0:
        correlation = float(spearmanr(high, low).statistic)
    return dict(descriptor_dimension=features.shape[1], explained_variance_ratio=variance,
                pair_distance_spearman=correlation, distance_sample_frames=len(idx),
                method_summary=group_statistics(features, np.array([row['method'] for row in rows])))


def axes_text(summary):
    variance = summary['explained_variance_ratio']
    labels = [f'PC{i}' if var is None else f'PC{i} ({var:.1%})'
              for i, var in enumerate(variance, 1)]
    caption = ('所有结构的指纹相同，坐标重合，方差占比无定义。' if variance[0] is None
               else f'两轴解释 {sum(variance):.1%} 的结构指纹方差')
    return labels, caption


def draw_png(target, material, grouped, styles, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = ['Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    for file in (Path('/mnt/c/Windows/Fonts/msyh.ttc'), Path('C:/Windows/Fonts/msyh.ttc')):
        if file.is_file():
            font_manager.fontManager.addfont(str(file))
            break
    available = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family': [font for font in fonts if font in available],
                         'axes.unicode_minus': False, 'text.parse_math': False})
    fig, ax = plt.subplots(figsize=(9.5, max(5.7, 2.6 + .28*len(grouped))), layout='constrained')
    labels, caption = axes_text(summary)
    ax.set_title(f'{material}   ·   结构空间', loc='left', fontsize=16, pad=10)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.grid(color='#e5ebed', linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[['right', 'top']].set_visible(False)
    for name, items in grouped.items():
        color, marker, _ = styles[name]
        ax.scatter([r['PC1'] for r in items], [r['PC2'] for r in items], s=29,
                   c=color, marker=marker, alpha=.74, edgecolors='white', linewidths=.35,
                   label=f'{name} ({len(items)})')
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend(loc='center left', bbox_to_anchor=(1.02, .5), frameon=False)
    fig.suptitle(caption, fontsize=10, color='#4B626C')
    fig.savefig(target, dpi=220, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)


SELECT_POINTS_JS = """
const graph = document.getElementById('projection');
const panel = document.getElementById('selection');
const select = document.getElementById('frames');
const details = document.getElementById('details');
let nearby = [];
function showFrame() {
  const p = nearby[Number(select.value)];
  if (!p) return;
  const c = p.trace.customdata[p.index];
  details.textContent = [p.trace.name, '文件第 ' + c[0] + ' 帧', c[1], c[2], c[3], c[4]]
    .filter(Boolean).join('  ·  ');
}
select.addEventListener('change', showFrame);
graph.on('plotly_click', function(event) {
  if (!event.points.length) return;
  const pt = event.points[0];
  const xp = graph._fullLayout.xaxis, yp = graph._fullLayout.yaxis;
  const px = xp.l2p(pt.x), py = yp.l2p(pt.y);
  nearby = [];
  graph.data.forEach(function(trace) {
    if (trace.visible === 'legendonly' || trace.visible === false) return;
    for (let i = 0; i < trace.x.length; i++) {
      const distance = Math.hypot(xp.l2p(trace.x[i])-px, yp.l2p(trace.y[i])-py);
      if (distance <= 7) nearby.push({trace: trace, index: i, distance: distance});
    }
  });
  nearby.sort((a,b) => a.distance - b.distance);
  select.replaceChildren();
  nearby.forEach(function(p, i) {
    const item = document.createElement('option');
    item.value = i;
    item.textContent = p.trace.name + '  ·  第 ' + p.trace.customdata[p.index][0] + ' 帧';
    select.appendChild(item);
  });
  panel.hidden = !nearby.length;
  showFrame();
});
"""


def draw_html(target, material, grouped, styles, summary):
    import plotly.graph_objects as go

    labels, caption = axes_text(summary)
    fig = go.Figure()
    for name, items in grouped.items():
        color, _, marker = styles[name]
        # Plain lists keep trace coordinates directly available to the offline overlap picker.
        fig.add_scatter(x=[r['PC1'] for r in items], y=[r['PC2'] for r in items],
                        name=escape(name), mode='markers',
                        customdata=[[r['frame'], escape(r['formula']), escape(r['split']),
                                     escape(r['source_id']), escape(r['source_file'])] for r in items],
                        marker=dict(color=color, symbol=marker, size=8, opacity=.72),
                        hovertemplate=('%{fullData.name} · 文件第 %{customdata[0]} 帧'
                                       '<br>%{customdata[1]}  %{customdata[2]}  %{customdata[3]}'
                                       '<br>PC1 %{x:.5g}  PC2 %{y:.5g}<extra></extra>'))
    fig.update_layout(template='plotly_white', title=f'{escape(material)} · 结构空间',
                      xaxis_title=labels[0], yaxis_title=labels[1], yaxis_scaleanchor='x',
                      legend=dict(orientation='h'), margin=dict(t=55, b=60, l=66, r=22),
                      font=dict(family='Microsoft YaHei, Noto Sans CJK SC, sans-serif'))
    fragment = fig.to_html(full_html=False, include_plotlyjs=True, div_id='projection',
                           config={'responsive': True, 'displaylogo': False, 'scrollZoom': True},
                           default_height='70vh', post_script=SELECT_POINTS_JS)
    count = sum(map(len, grouped.values()))
    html_text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(material)} · 结构空间</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;margin:1rem;color:#29424b}}main{{max-width:1200px;margin:auto}}
#selection{{padding:.6rem;background:#f2f7f7}}#details{{overflow-wrap:anywhere}}select{{max-width:100%}}</style>
</head><body><main><p>{count} 个结构 · {len(grouped)} 种方法 · {caption}</p>
<p>点击图例可显示或隐藏方法，框选可放大。点选结构可查看帧号和来源。</p>
<div id="selection" hidden><label>此处的帧 <select id="frames"></select></label><div id="details"></div></div>
{fragment}</main></body></html>"""
    target.write_text(html_text, encoding='utf-8')


def run(config_path):
    material, groups, target = load_config(config_path)
    target.parent.mkdir(exist_ok=True, parents=True)
    # The job queue launches processes inside the result directory. Release that directory
    # before publishing the completed bundle, especially on Windows-mounted drives.
    if Path.cwd() == target:
        os.chdir(target.parent)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError(f'输出子目录已被占用：{target}')
    rows, features, species, sources = read_inputs(material, groups)
    summary = project(rows, features)
    summary.update(material=material, frames=len(rows), species=species, sources=sources,
                   soap_parameters=SOAP_OPTIONS, versions={name: version(name) for name in
                       ('numpy', 'ase', 'dscribe', 'scikit-learn', 'scipy', 'matplotlib', 'plotly')})
    grouped = {method: [] for method in groups}
    for row in rows:
        grouped[row['method']].append(row)
    styles = {name: KNOWN_STYLES.get(name, (PALETTE[i % len(PALETTE)], *MARKERS[i % len(MARKERS)]))
              for i, name in enumerate(groups)}
    # Publish all four files together. rmdir only accepts a still-empty destination.
    with tempfile.TemporaryDirectory(prefix='.projection-', dir=target.parent) as scratch:
        ready = Path(scratch) / 'ready'
        ready.mkdir()
        draw_png(ready / 'projection.png', material, grouped, styles, summary)
        draw_html(ready / 'projection.html', material, grouped, styles, summary)
        with (ready/'coordinates.csv').open('w', encoding='utf-8-sig', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        (ready/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                     allow_nan=False), encoding='utf-8')
        if target.exists():
            target.rmdir()
        ready.rename(target)
    print(f'完成：{target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    try:
        run(args.config.resolve())
    except (ValueError, OSError) as error:
        sys.exit(str(error))
