#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генерирует синтетический CUE-альбом для проверки convert_cue:
4 трека, у каждого своя частота тона (чтобы проверить границы нарезки),
названия на русском (в .cue пишутся в cp1251 - проверка кодировки),
у трека 3 есть pregap (INDEX 00).
"""
import os
import sys
import numpy as np
import soundfile as sf

sr = 44100
# (старт_сек, тон_Гц, название)
TRACKS = [
    (0.0,  220.0, 'Вступление'),
    (10.0, 330.0, 'Песня о звуке'),
    (22.5, 440.0, 'Тихая гитара'),   # pregap с 21.0 c (INDEX 00)
    (35.0, 550.0, 'Финал'),
]
DUR = 45.0

t = np.arange(int(sr * DUR)) / sr
audio = np.zeros((len(t), 2), np.float32)
for i, (start, f0, _) in enumerate(TRACKS):
    end = TRACKS[i + 1][0] if i + 1 < len(TRACKS) else DUR
    m = (t >= start) & (t < end)
    tone = 0.3 * np.sin(2 * np.pi * f0 * t[m])
    audio[m, 0] = tone
    audio[m, 1] = tone
# немного независимого шума, чтобы ambient не был пустым
rng = np.random.default_rng(11)
audio += 0.01 * rng.standard_normal(audio.shape).astype(np.float32)

out_dir = sys.argv[1] if len(sys.argv) > 1 else '/tmp/s51cue'
os.makedirs(out_dir, exist_ok=True)
wav_path = os.path.join(out_dir, 'Альбом Гром.wav')
sf.write(wav_path, audio, sr, subtype='PCM_16')


def mmssff(sec):
    frames = int(round(sec * 75))
    s, ff = divmod(frames, 75)
    m, s = divmod(s, 60)
    return f'{m:02d}:{s:02d}:{ff:02d}'


lines = [
    'REM GENRE "Test"',
    'REM DATE 2026',
    'PERFORMER "Тестовый Ансамбль"',
    'TITLE "Альбом Гром"',
    f'FILE "{os.path.basename(wav_path)}" WAVE',
]
for i, (start, f0, title) in enumerate(TRACKS):
    lines.append(f'  TRACK {i + 1:02d} AUDIO')
    lines.append(f'    TITLE "{title}"')
    if i == 2:  # pregap у третьего трека
        lines.append(f'    INDEX 00 {mmssff(start - 1.5)}')
    lines.append(f'    INDEX 01 {mmssff(start)}')

cue_path = os.path.join(out_dir, 'Альбом Гром.cue')
with open(cue_path, 'w', encoding='cp1251') as f:
    f.write('\n'.join(lines) + '\n')

print(f'Образ: {wav_path}')
print(f'CUE:   {cue_path}  (cp1251, {len(TRACKS)} трека, pregap у №3)')
for i, (start, f0, title) in enumerate(TRACKS):
    print(f'  {i + 1:02d} {mmssff(start)}  {f0:.0f} Гц  {title}')
