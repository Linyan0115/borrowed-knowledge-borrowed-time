"""Extract per-minute activity timelines and example walking windows for the figures.
Usage: python figures/prep_data.py /path/to/capture24   (uses participants P001-P003)"""
import pandas as pd, numpy as np, glob, os, sys
DATA = sys.argv[1] if len(sys.argv) > 1 else "capture24"
os.makedirs("fig", exist_ok=True)
d = pd.read_csv(os.path.join(DATA, 'annotation-label-dictionary.csv'), dtype=str).set_index('annotation')
out = {}
for f in sorted(glob.glob(os.path.join(DATA, 'P00[1-3].csv.gz')) + glob.glob(os.path.join(DATA, 'P00[1-3]_csv.gz'))):
    pid = f.split('/')[-1][:4]
    cats = pd.CategoricalDtype(categories=d.index.unique().tolist())
    df = pd.read_csv(f, usecols=['time','x','y','z','annotation'],
                     dtype={'x':'f4','y':'f4','z':'f4','annotation':cats})
    t0 = pd.to_datetime(df['time'].iloc[0])
    ann = df['annotation']
    wal = ann.map(d['label:Walmsley2020']).astype(object).to_numpy()
    wil = ann.map(d['label:WillettsSpecific2018']).astype(object).to_numpy()
    n = len(df)//6000*6000
    # per-minute majority Walmsley label (or None)
    wm = wal[:n].reshape(-1, 6000)
    minute = []
    for row in wm:
        vals, cnt = np.unique(row[pd.notna(row)].astype(str), return_counts=True) if pd.notna(row).any() else ([], [])
        minute.append(vals[np.argmax(cnt)] if len(cnt) and cnt.max() > 3000 else '')
    # one clean 10-s walking window: first window fully labeled walking, after 6 am
    xyz = df[['x','y','z']].to_numpy()
    is_walk = (wil == 'walking')
    win = 500; best, best_sc = None, -1
    idx = np.nonzero(is_walk)[0]
    for st in range(0, len(df) - win, 250):
        if not (is_walk[st] and is_walk[st + win - 1]) or not is_walk[st:st + win].all():
            continue
        w = xyz[st:st + win]
        if np.abs(np.diff(w, axis=0)).max() > 0.8:
            continue
        vm = np.sqrt((w ** 2).sum(1)); vm = vm - vm.mean()
        P = np.abs(np.fft.rfft(vm)) ** 2; f = np.fft.rfftfreq(win, 0.01)
        sc = P[(f >= 1.4) & (f <= 2.6)].sum() / (P[1:].sum() + 1e-9) * min(1.0, vm.std() / 0.15)
        if sc > best_sc:
            best, best_sc = st, sc
    seg = xyz[best:best + win]
    cands = [best_sc]
    sit = None
    is_sit = (wil == 'sitting')
    for s in range(0, len(df)-win, 500):
        if is_sit[s:s+win].all():
            sit = xyz[s:s+win]; break
    out[pid] = dict(t0=str(t0), minute=np.array(minute), walk=seg, sit=sit)
    print(pid, t0, len(minute), 'walk candidates:', len(cands), 'sit found:', sit is not None)
np.save('fig/realdata.npy', out, allow_pickle=True)
