#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генерирует синтетический стереотест для проверки апмикса:
  - "вокал" 220 Гц с вибрато, в центре, речеподобными всплесками;
  - "гитара" 770+1540 Гц с тремоло, жёстко слева (1-4 с);
  - "синт" 330 Гц, жёстко справа (2-4.5 с);
  - "бас" 55 Гц, в центре, всюду;
  - "зал" - независимый розовый шум в L и R (некогерентный ambient).
"""
import sys
import numpy as np
import soundfile as sf
from scipy import signal

sr = 44100
dur = 5.0
t = np.arange(int(sr * dur)) / sr
rng = np.random.default_rng(7)


def smooth(x, ms):
    k = max(int(sr * ms / 1000), 1)
    w = signal.windows.hann(k * 2 + 1)
    return np.convolve(x, w / w.sum(), mode='same')


# Вокал: 220 Гц, вибрато, всплески
f0 = 220.0 * (1.0 + 0.01 * np.sin(2 * np.pi * 5.0 * t))
ph = 2 * np.pi * np.cumsum(f0) / sr
vocal = sum(np.sin(n * ph) / n for n in range(1, 6))
vocal /= np.abs(vocal).max()
vocal_env = smooth((np.sin(2 * np.pi * 1.1 * t + 0.3) > -0.2).astype(float), 60)
vocal = 0.35 * vocal * vocal_env

# Гитара слева: 770 + 1540 Гц (вне гармоник вокала 220*n), тремоло
guit = np.sin(2 * np.pi * 770 * t) + 0.4 * np.sin(2 * np.pi * 1540 * t)
guit /= np.abs(guit).max()
guit_env = smooth(((t >= 1.0) & (t <= 4.0)).astype(float), 10)
guit_env *= (0.5 + 0.5 * np.cos(2 * np.pi * 6.0 * t))
guit = 0.22 * guit * guit_env

# Синт справа: 330 Гц
syn_env = smooth(((t >= 2.0) & (t <= 4.5)).astype(float), 10)
syn = 0.22 * np.sin(2 * np.pi * 330 * t) * syn_env

# Бас в центре
bass = 0.28 * np.sin(2 * np.pi * 55.0 * t)

# Розовый шум (некогерентный ambient)
pink_b = [0.049922035, -0.0959935, 0.05061226, -0.00940692]
ambL = signal.lfilter(pink_b, [1.0], rng.standard_normal(len(t)))
ambR = signal.lfilter(pink_b, [1.0], rng.standard_normal(len(t)))
ambL = 0.06 * ambL / np.abs(ambL).max()
ambR = 0.06 * ambR / np.abs(ambR).max()

L = vocal + guit + bass + ambL
R = vocal + syn + bass + ambR
st = np.stack([L, R], axis=1)
st *= 0.9 / np.abs(st).max()

out = sys.argv[1] if len(sys.argv) > 1 else '/tmp/s51test/test.wav'
sf.write(out, st.astype(np.float32), sr, subtype='FLOAT')
print(f'Тест записан: {out}  ({dur} c, {sr} Гц)')
