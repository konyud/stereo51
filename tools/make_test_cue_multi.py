#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Синтетический CUE-альбом, РАЗБИТЫЙ на файлы (по файлу на трек), для
проверки multi-file CUE:
  - 4 файла flac, у каждого свой тон (220/330/440/550 Гц);
  - у трека 2 pregap: файл начинается с 112 кадров (1.49 c) тишины,
    INDEX 00 00:00:00, INDEX 01 00:01:37 (время - от начала своего файла);
  - .cue ссылается на "*.wav", а реальные файлы ".flac" - проверка
    поиска по расширениям; кодировка cue - cp1251.
"""
import os
import sys
import numpy as np
import soundfile as sf

sr = 44100
GAP_FRAMES = 112  # 112/75 c ~= 1.493 c

# (имя файла, тон Гц, pregap_кадры, длительность тона с)
TRACKS = [
    ('01 - Вступление',    220.0, 0,          10.0),
    ('02 - Песня о звуке', 330.0, GAP_FRAMES, 10.0),
    ('03 - Тихая гитара',  440.0, 0,          12.0),
    ('04 - Финал',         550.0, 0,          10.0),
]

out_dir = sys.argv[1] if len(sys.argv) > 1 else '/tmp/s51cuemulti'
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(5)

for name, f0, gap_frames, dur in TRACKS:
    gap_s = gap_frames / 75.0
    n = int(round(sr * (gap_s + dur)))
    t = np.arange(n) / sr
    tone = np.zeros(n)
    m = t >= gap_s
    tone[m] = 0.3 * np.sin(2 * np.pi * f0 * (t[m] - gap_s))
    st = np.stack([tone, tone], axis=1)
    st += 0.01 * rng.standard_normal(st.shape)
    sf.write(os.path.join(out_dir, name + '.flac'),
             st.astype(np.float32), sr, subtype='PCM_16')
    print(f'{name}.flac: ' + (f'pregap {gap_s:.2f} c + ' if gap_frames else '')
          + f'{dur:.1f} c тон {f0:.0f} Гц')


def mmssff(frames):
    s, ff = divmod(frames, 75)
    m, s = divmod(s, 60)
    return f'{m:02d}:{s:02d}:{ff:02d}'


lines = [
    'REM GENRE "Test"',
    'PERFORMER "Тестовый Ансамбль"',
    'TITLE "Альбом Осколки"',
]
for i, (name, f0, gap_frames, dur) in enumerate(TRACKS):
    # в cue ссылки на .wav, файлы на диске .flac - проверяем поиск по расширениям
    lines.append(f'FILE "{name}.wav" WAVE')
    lines.append(f'  TRACK {i + 1:02d} AUDIO')
    lines.append(f'    TITLE "{name.split(" - ", 1)[1]}"')
    if gap_frames:
        lines.append(f'    INDEX 00 {mmssff(0)}')
        lines.append(f'    INDEX 01 {mmssff(gap_frames)}')
    else:
        lines.append(f'    INDEX 01 {mmssff(0)}')

cue_path = os.path.join(out_dir, 'Альбом Осколки.cue')
with open(cue_path, 'w', encoding='cp1251') as f:
    f.write('\n'.join(lines) + '\n')
print(f'CUE: {cue_path}  (cp1251, {len(TRACKS)} FILE, pregap у трека 02)')
