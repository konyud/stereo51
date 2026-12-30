#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Проверка маршрутизации каналов апмикса: энергия известных полос
в каждом из 6 каналов. Используется вместе с make_test_stereo.py."""
import sys
import numpy as np
import soundfile as sf
from scipy import signal

BANDS = [
    ('бас 55Гц (центр) ', 45, 65),
    ('вокал 220Гц (центр)', 200, 240),
    ('гит 770Гц (слева) ', 745, 795),
    ('синт 330Гц (справа)', 310, 350),
    ('зал 3-8кГц (ambient)', 3000, 8000),
]
CH = ['FL', 'FR', 'FC', 'LFE', 'SL', 'SR']


def band_db(x, sr, lo, hi):
    f, P = signal.welch(x, sr, nperseg=8192)
    m = (f >= lo) & (f <= hi)
    e = float(np.sum(P[m]))
    return 10 * np.log10(max(e, 1e-24))


def main():
    up_path = sys.argv[1]
    data, sr = sf.read(up_path, always_2d=True)
    if data.shape[1] != 6:
        raise SystemExit(f'Ожидалось 6 каналов, получено {data.shape[1]}')
    print(f'{up_path}: 5.1, {sr} Гц, {len(data)/sr:.1f} c')
    hdr = ' ' * 21 + ''.join(f'{c:>9}' for c in CH)
    print(hdr)
    for name, lo, hi in BANDS:
        row = [band_db(data[:, i], sr, lo, hi) for i in range(6)]
        print(f'{name:<21}' + ''.join(f'{v:9.1f}' for v in row))


if __name__ == '__main__':
    main()
