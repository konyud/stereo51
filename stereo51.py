#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stereo -> 5.1 апмикс с direct/ambient разложением (когерентностный метод).

Метод (то же семейство, что direct/ambient у C. Faller и ядро коммерческих
апмиксеров типа NUGEN Halo / Penteo):

  1. STFT сигналов L/R.
  2. В каждой частотной полосе строится сглаженная по времени взаимная
     спектральная матрица 2x2 и раскладывается на собственные векторы:
       - доминирующий собственный вектор = направление панорамы когерентного
         ("прямого") звука в этой полосе в этот момент;
       - отношение собственных чисел = доля прямого звука против ambient-части
         (реверберация, "ширина", зал, толпа).
  3. Маршрутизация:
       FL/FR - прямой звук (исходный стереообраз сохраняется) + немного ambient;
       FC    - только околецентровый прямой контент (регулируемая доля,
               частично вычитается из L/R, чтобы центр не дублировался);
       SL/SR - ambient-часть: декоррелированная, с ФНЧ и регулировкой уровня;
       LFE   - ФНЧ-сумма фронтальных каналов (bass management).

Выход: 6 каналов в порядке FL FR FC LFE SL SR (стандартный 5.1 WAV/FLAC).

Поддержка CUE: и однофайловый образ (файл + .cue), и рип, разбитый на файлы
(каждый трек в своём FILE). Все файлы склеиваются и конвертируются целиком
(разложение по всему альбому, границы треков не ломают математику), затем
либо нарезается на отдельные 5.1-треки (границы - INDEX 01 на общем
таймлайне, pregap следующего трека остаётся в конце предыдущего - конвенция
EAC), либо пишется один 5.1-файл с обновлённым .cue (INDEX-времена
пересчитываются на общий таймлайн).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy import signal

EPS = 1e-12


class ConvertAborted(Exception):
    """Пользователь отменил конвертацию (колбэк прогресса вернул False)."""

PRESETS = {
    # center_amount  - сколько околецентрового прямого звука уходит в FC (0..1)
    # center_width   - полуширина "центра" по панораме (0..1: 0.35 ~ узкий центр)
    # front_amb      - доля ambient, остающаяся во фронте (фронт не "сухой")
    # surr_amount    - усиление ambient-части в тылы
    # surr_lpf       - ФНЧ тылов, Гц (0 = выкл); ~7-8 кГц делают тылы мягче
    # surr_gain_db   - итоговый трим тылов
    # lfe_lpf/lfe_db - сабвуферный канал
    'music': dict(center_amount=0.35, center_width=0.35, front_amb=0.45,
                  surr_amount=0.95, surr_lpf=8000, surr_gain_db=4.0,
                  decorrelate=True, lfe_lpf=110, lfe_gain_db=-3.0),
    'film': dict(center_amount=0.70, center_width=0.45, front_amb=0.35,
                 surr_amount=1.00, surr_lpf=7000, surr_gain_db=4.0,
                 decorrelate=True, lfe_lpf=120, lfe_gain_db=-3.0),
}

# Задержки/коэффициенты подбраны так, чтобы сумма коэффициентов (коэффициент
# передачи на НЧ) у обоих каналов совпадала - иначе тылы перекашивает на
# розовоподобном сигнале.
DECOR_TAPS_L = ((11.7, 0.40), (23.3, 0.25))
DECOR_TAPS_R = ((8.9, 0.45), (17.9, 0.20))


def db2lin(db):
    return 10.0 ** (db / 20.0)


def read_audio(path):
    """Читает аудио; если формат не поддержан libsndfile - конвертирует через ffmpeg."""
    try:
        data, sr = sf.read(path, always_2d=True, dtype='float32')
        return data, sr
    except Exception:
        tmpdir = tempfile.mkdtemp(prefix='s51_')
        tmp = os.path.join(tmpdir, 'in.wav')
        r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', path, '-vn',
                            '-c:a', 'pcm_f32le', tmp])
        if r.returncode != 0 or not os.path.exists(tmp):
            raise RuntimeError(f'Не удалось прочитать файл: {path}')
        data, sr = sf.read(tmp, always_2d=True, dtype='float32')
        return data, sr


def decorrelate(x, sr, taps):
    """Короткие гребёнки с разными задержками: энергия сохраняется,
    взаимная корреляция между L- и R-версиями ambient падает."""
    y = x.astype(np.float64).copy()
    acc = 1.0
    for d_ms, g in taps:
        k = int(round(d_ms * sr / 1000.0))
        if 0 < k < len(x):
            y[k:] += g * x[:-k]
            acc += g * g
    return (y / np.sqrt(acc)).astype(np.float32)


def lowpass(x, sr, fc, order=4):
    sos = signal.butter(order, min(fc, sr / 2 - 1), 'low', fs=sr, output='sos')
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def upmix_stereo(L, R, sr, p, debug=None, progress=None):
    """Ядро: direct/ambient разложение в STFT-области. Возвращает FL..SR (без LFE).
    debug: если dict - в него складываются промежуточные массивы последнего чанка.
    progress: callable(доля_готовности 0..1) -> bool; False = прервать (ConvertAborted)."""
    N = len(L)
    win = int(getattr(p, 'window', 4096))
    hop = win // 4
    w = signal.windows.hann(win, sym=False).astype(np.float32)
    nframes = int(np.ceil((N + win - 1) / hop))
    pad = (nframes - 1) * hop + win
    Lp = np.zeros(pad, np.float32); Lp[:N] = L
    Rp = np.zeros(pad, np.float32); Rp[:N] = R

    # Нормировка OLA (сумма сдвинутых w^2)
    norm = np.zeros(pad, np.float64)
    w2 = (w * w).astype(np.float64)
    for s in range(0, (nframes - 1) * hop + 1, hop):
        norm[s:s + win] += w2

    outs = {c: np.zeros(pad, np.float32) for c in ('FL', 'FR', 'FC', 'SL', 'SR')}
    alpha = float(np.exp(-hop / (sr * max(p.smooth_tc, 1e-3))))
    T_chunk = 1024
    win_idx = np.arange(win)

    # Состояние EMA, прайминг первым фреймом (чтобы не было "раскачки" на старте)
    XL0 = np.fft.rfft(Lp[:win] * w).astype(np.complex64)
    XR0 = np.fft.rfft(Rp[:win] * w).astype(np.complex64)
    S_LL = (XL0.real ** 2 + XL0.imag ** 2).astype(np.float32)
    S_RR = (XR0.real ** 2 + XR0.imag ** 2).astype(np.float32)
    S_LR = (XL0 * np.conj(XR0)).astype(np.complex64)

    for t0 in range(0, nframes, T_chunk):
        t1 = min(t0 + T_chunk, nframes)
        starts = np.arange(t0, t1, dtype=np.int64) * hop
        T = len(starts)

        # --- STFT чанка ---
        idx = starts[:, None] + win_idx[None, :]
        XL = np.fft.rfft(Lp[idx] * w[None, :], axis=1).astype(np.complex64)
        XR = np.fft.rfft(Rp[idx] * w[None, :], axis=1).astype(np.complex64)
        F = XL.shape[1]

        # --- EMA-сглаженные спектры (текущие оценки взаимной спектральной матрицы) ---
        sLL = np.empty((T, F), np.float32)
        sRR = np.empty((T, F), np.float32)
        sLR = np.empty((T, F), np.complex64)
        one_a = 1.0 - alpha
        for i in range(T):
            xl, xr = XL[i], XR[i]
            S_LL = alpha * S_LL + one_a * (xl.real ** 2 + xl.imag ** 2)
            S_RR = alpha * S_RR + one_a * (xr.real ** 2 + xr.imag ** 2)
            S_LR = alpha * S_LR + one_a * (xl * np.conj(xr))
            sLL[i] = S_LL
            sRR[i] = S_RR
            sLR[i] = S_LR

        # --- Собственное разложение 2x2 [[A, C], [C*, B]] ---
        A, B, C = sLL, sRR, sLR
        half = 0.5 * (A - B)
        disc = np.sqrt(half * half + (C.real ** 2 + C.imag ** 2))
        tot = 0.5 * (A + B)
        lam1 = tot + disc
        lam2 = np.maximum(tot - disc, 0.0)

        # Доминирующий собственный вектор v ~ [C, lam1 - A]; вырожденный случай
        # (C=0, A>=B) -> fallback [lam1 - B, C]; совсем вырожденный -> [1, 0].
        vL = C.copy()
        vR = (lam1 - A).astype(np.complex64)
        n1 = C.real ** 2 + C.imag ** 2 + (lam1 - A) ** 2
        fL = (lam1 - B).astype(np.complex64)
        n2 = (lam1 - B) ** 2 + C.real ** 2 + C.imag ** 2
        use_fb = n1 < 1e-30
        vL = np.where(use_fb, fL, vL)
        vR = np.where(use_fb, C, vR)
        dead = np.minimum(n1, n2) < 1e-30
        vL = np.where(dead, np.complex64(1.0), vL)
        vR = np.where(dead, np.complex64(0.0), vR)
        vn = np.sqrt(vL.real ** 2 + vL.imag ** 2 + vR.real ** 2 + vR.imag ** 2)
        vn = np.maximum(vn, 1e-30).astype(np.float32)
        vnL = (vL / vn).astype(np.complex64)
        vnR = (vR / vn).astype(np.complex64)

        # --- Проекции: прямой звук вдоль v, остаток - ambient ---
        proj = np.conj(vnL) * XL + np.conj(vnR) * XR
        dL = vnL * proj
        dR = vnR * proj
        aL = XL - dL
        aR = XR - dR

        # Маска прямого/ambient по "рангу" поля: 1 = чистый прямой звук,
        # 0.5 = полностью некогерентный ambient.
        D = lam1 / np.maximum(lam1 + lam2, EPS)
        g = np.clip(2.0 * D - 1.0, 0.0, 1.0)
        gd = np.sqrt(g).astype(np.float32)
        ga = np.sqrt(1.0 - g).astype(np.float32)
        dL *= gd; dR *= gd
        aL *= ga; aR *= ga

        # --- Центр: только то, что панорамировано близко к центру ---
        pan = (vnR.real ** 2 + vnR.imag ** 2) - (vnL.real ** 2 + vnL.imag ** 2)
        xw = np.clip(1.0 - np.abs(pan) / max(p.center_width, 1e-3), 0.0, 1.0)
        wc = xw * xw * (3.0 - 2.0 * xw)          # smoothstep
        cf = (p.center_amount * wc).astype(np.float32)

        FCb = 0.7071 * cf * (dL + dR)
        FLb = dL * (1.0 - 0.5 * cf) + p.front_amb * aL
        FRb = dR * (1.0 - 0.5 * cf) + p.front_amb * aR
        SLb = p.surr_amount * aL
        SRb = p.surr_amount * aR

        if debug is not None:
            debug.update(dict(XL=XL.copy(), XR=XR.copy(), A=A.copy(), B=B.copy(),
                              C=C.copy(), lam1=lam1.copy(), lam2=lam2.copy(),
                              vnL=vnL.copy(), vnR=vnR.copy(), D=D.copy(), g=g.copy(),
                              cf=cf.copy(), dL=dL.copy(), dR=dR.copy(),
                              aL=aL.copy(), aR=aR.copy(),
                              starts=starts.copy()))

        # --- Обратный STFT и OLA ---
        for name, Xb in (('FL', FLb), ('FR', FRb), ('FC', FCb),
                         ('SL', SLb), ('SR', SRb)):
            td = np.fft.irfft(Xb, n=win, axis=1)
            td *= w[None, :].astype(np.float64)
            buf = outs[name]
            for i in range(T):
                s = int(starts[i])
                buf[s:s + win] += td[i]

        if progress is not None:
            if progress(t1 / nframes) is False:
                raise ConvertAborted()

    # Делить можно только там, где окно реально набрало вес; у самых первых
    # сэмплов hann^2 ~ 1e-13, и деление на "пол" дало бы гигантский шип.
    nrm = norm[:N]
    valid = nrm > 1e-4
    result = {}
    for c, buf in outs.items():
        r = np.zeros(N, np.float32)
        np.divide(buf[:N], nrm, out=r, where=valid)
        result[c] = r
    return result


def upmix_mono(M, sr, p, log=print):
    """Моно -> 5.1: фронт честно, тылы синтезируются декорреляцией."""
    log('ВНИМАНИЕ: вход моно - тылы будут синтетическими (декорреляция), '
        'это единственный честный способ получить их из моно.')
    FL = M.copy()
    FR = M.copy()
    FC = (0.7071 * M).astype(np.float32)
    amb = lowpass(M, sr, min(p.surr_lpf or 7000, 7000))
    SL = decorrelate(amb, sr, DECOR_TAPS_L)
    SR = decorrelate(amb, sr, DECOR_TAPS_R)
    g = db2lin(-6.0)
    SL *= g; SR *= g
    return {'FL': FL, 'FR': FR, 'FC': FC, 'SL': SL, 'SR': SR}


def convert(input_path, output_path, p, *, no_lfe=False, trim_db=0.0,
            bit_depth=24, progress=None, log=print, data=None, sr=None):
    """Полный конвейер: чтение -> апмикс -> пост-обработка -> запись.

    p: объект с параметрами пресета (center_amount, center_width, front_amb,
       surr_amount, surr_lpf, surr_gain_db, decorrelate, lfe_lpf, lfe_gain_db,
       smooth_tc) + window.
    data/sr: если переданы - читать input_path не нужно (уже готовы
       (N, 1|2) float32); input_path используется только в логе.
    progress: callable(доля 0..1) -> bool (False = отменить).
    log: куда печатать (CLI - print, GUI - очередь в текстовое поле).
    Бросает ValueError/RuntimeError/ConvertAborted.
    """
    if data is None:
        data, sr = read_audio(input_path)
    if data.shape[1] > 2:
        raise ValueError('Вход должен быть стерео или моно, '
                         f'а в файле {data.shape[1]} каналов.')

    log(f'Вход: {input_path}  [{data.shape[1]} канал(а), {sr} Гц, '
        f'{len(data) / sr:.1f} c]')
    log(f'Настройки: center={p.center_amount:.2f} (ширина {p.center_width:.2f}) | '
        f'front_amb={p.front_amb:.2f} | тылы: кол-во={p.surr_amount:.2f}, '
        f'{p.surr_gain_db:+.1f} дБ, ФНЧ {p.surr_lpf or "выкл"} Гц, '
        f'декорр.={"вкл" if p.decorrelate else "выкл"} | '
        f'LFE={"вкл" if not no_lfe else "выкл"}'
        + ('' if no_lfe else f' ({p.lfe_lpf} Гц, {p.lfe_gain_db:+.1f} дБ)')
        + f' | сглаживание={p.smooth_tc:.2f} c | окно STFT={p.window}')

    if data.shape[1] == 2:
        ch = upmix_stereo(data[:, 0].copy(), data[:, 1].copy(), sr, p,
                          progress=progress)
    else:
        ch = upmix_mono(data[:, 0].copy(), sr, p, log=log)
        if progress is not None:
            progress(1.0)

    FL, FR, FC, SL, SR = ch['FL'], ch['FR'], ch['FC'], ch['SL'], ch['SR']

    # LFE из фронтальной суммы (восстанавливаем то, что ушло в центр)
    if no_lfe:
        LFE = np.zeros_like(FL)
    else:
        front_sum = 0.5 * (FL + FR) + 0.7071 * FC
        LFE = lowpass(front_sum, sr, p.lfe_lpf) * db2lin(p.lfe_gain_db)

    # Пост-обработка тылов: декорреляция + ФНЧ + трим
    if p.decorrelate:
        SL = decorrelate(SL, sr, DECOR_TAPS_L)
        SR = decorrelate(SR, sr, DECOR_TAPS_R)
    if p.surr_lpf and p.surr_lpf > 0:
        SL = lowpass(SL, sr, p.surr_lpf)
        SR = lowpass(SR, sr, p.surr_lpf)
    SL *= db2lin(p.surr_gain_db)
    SR *= db2lin(p.surr_gain_db)

    out = np.stack([FL, FR, FC, LFE, SL, SR], axis=1).astype(np.float32)

    if trim_db:
        out *= db2lin(trim_db)

    peak = float(np.abs(out).max())
    if peak > 0.99:
        out *= 0.99 / peak
        log(f'Пик превышал 0 dBFS ({20 * np.log10(peak):+.2f} дБ) - '
            f'все каналы притушены на {20 * np.log10(0.99 / peak):.2f} дБ.')

    ext = os.path.splitext(output_path)[1].lower()
    bits = bit_depth
    if ext in ('.wav', '.flac'):
        if ext == '.flac' and bits == 32:
            bits = 24   # FLAC не хранит 32-битный целочисленный поток
            log('Примечание: FLAC поддерживает максимум 24 бита - выхожу в 24.')
        subtype = f'PCM_{bits}'
    else:
        subtype = None
    sf.write(output_path, out, sr, subtype=subtype)

    names = ('FL', 'FR', 'FC', 'LFE', 'SL', 'SR')
    fmt = f'PCM {bits}-bit' if subtype else ext.lstrip('.') or 'audio'
    log(f'Выход: {output_path}  [5.1, {sr} Гц, {fmt}]')
    for i, nm in enumerate(names):
        c = out[:, i]
        rms = 20 * np.log10(max(np.sqrt(np.mean(c ** 2)), 1e-12))
        pk = 20 * np.log10(max(np.abs(c).max(), 1e-12))
        log(f'  {nm:>3}: RMS {rms:7.2f} dBFS   peak {pk:7.2f} dBFS')
    return output_path


# --------------------------------------------------------------------------
# CUE-образы
# --------------------------------------------------------------------------

_CUE_LINE = re.compile(r'^\s*(?:"([^"]*)"|(\S+))\s+(.*)$')


def _sanitize(name, max_len=180):
    """Имя файла без запрещённых символов."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip(' .')
    return (name[:max_len] or 'track')


def parse_cue(path):
    """Парсер CUE: REM, FILE, TRACK, TITLE, PERFORMER, INDEX.

    Поддерживает и однофайловые образы, и разбитые на файлы (каждый TRACK
    в своём FILE): по спецификации время INDEX отсчитывается от начала
    своего FILE, поэтому у каждого INDEX запоминается индекс файла.

    Возвращает dict: files=[имена из FILE], tracks=[{num, title, performer,
    start_frames + start_file_idx (INDEX 01), pregap_frames +
    pregap_file_idx|None (INDEX 00)}], meta={TITLE, PERFORMER, REM ...}.
    Время - кадры CUE (75/сек). Кодировка: UTF-8 (в т.ч. BOM), иначе cp1251.
    """
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'cp1251', 'latin-1'):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    cue_dir = os.path.dirname(os.path.abspath(path))
    files, tracks, meta = [], [], {}
    cur = None
    for line in text.splitlines():
        m = _CUE_LINE.match(line)
        if not m:
            continue
        key = (m.group(1) or m.group(2)).upper()
        rest = m.group(3).strip()
        if key == 'FILE':
            m2 = re.match(r'"([^"]*)"', rest)
            files.append(m2.group(1) if m2 else rest.split()[0])
        elif key == 'TRACK':
            if not files:
                raise ValueError('TRACK встретился раньше FILE - некорректный CUE')
            cur = dict(num=int(rest.split()[0]), title='', performer='',
                       start_frames=None, start_file_idx=None,
                       pregap_frames=0, pregap_file_idx=None)
            tracks.append(cur)
        elif key == 'TITLE':
            if cur is None:
                meta['TITLE'] = rest.strip('"')
            else:
                cur['title'] = rest.strip('"')
        elif key == 'PERFORMER':
            if cur is None:
                meta['PERFORMER'] = rest.strip('"')
            else:
                cur['performer'] = rest.strip('"')
        elif key == 'INDEX':
            parts = rest.split()
            if len(parts) != 2 or ':' not in parts[1]:
                continue
            n, tstamp = parts
            try:
                mm, ss, ff = tstamp.split(':')
                frames = (int(mm) * 60 + int(ss)) * 75 + int(ff)
            except ValueError:
                continue
            if cur is None:
                continue
            fidx = len(files) - 1
            if int(n) == 0:
                cur['pregap_frames'] = frames
                cur['pregap_file_idx'] = fidx
            elif int(n) == 1 and cur['start_frames'] is None:
                cur['start_frames'] = frames
                cur['start_file_idx'] = fidx
        elif key == 'REM':
            parts = rest.split(None, 1)
            if parts:
                meta['REM_' + parts[0].upper()] = parts[1].strip('"') if len(parts) > 1 else ''
    if not tracks:
        raise ValueError(f'В {path} не найдено треков (TRACK)')
    if not files:
        raise ValueError(f'В {path} нет строки FILE')
    for t in tracks:
        if t['start_frames'] is None:
            raise ValueError(f'Трек {t["num"]} без INDEX 01')
    return dict(files=files, tracks=tracks, meta=meta, dir=cue_dir)


_CUE_AUDIO_EXTS = ('.flac', '.wav', '.ape', '.wv', '.mp3', '.ogg', '.m4a', '.opus')


def _find_audio_file(cue_dir, name):
    """Ищет один аудиофайл: как записан в FILE, иначе по базовому имени."""
    cand = [os.path.join(cue_dir, name)]
    base = os.path.splitext(name)[0]
    for ext in _CUE_AUDIO_EXTS:
        cand.append(os.path.join(cue_dir, base + ext))
        cand.append(os.path.join(cue_dir, os.path.basename(base) + ext))
    for c in cand:
        if os.path.isfile(c):
            return c
    return None


def find_cue_files(cue):
    """Находит аудиофайлы для всех FILE из cue (в том же порядке)."""
    found, missing = [], []
    for name in cue['files']:
        p = _find_audio_file(cue['dir'], name)
        if p is None:
            missing.append(name)
        else:
            found.append(p)
    if missing:
        raise ValueError('Не найдены аудиофайлы образа (искал рядом с .cue): '
                         + '; '.join(f'"{n}"' for n in missing))
    return found


def _write_audio(out, sr, path, bits):
    """Пишет 6-канальный массив, выбирая subtype по расширению."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.wav', '.flac'):
        if ext == '.flac' and bits == 32:
            bits = 24
        sf.write(path, out, sr, subtype=f'PCM_{bits}')
    else:
        sf.write(path, out, sr)
    return bits


def _fmt_mmssff(frames):
    s, ff = divmod(frames, 75)
    m, s = divmod(s, 60)
    return f'{m:02d}:{s:02d}:{ff:02d}'


def convert_cue(cue_path, out_dir, p, *, mode='tracks', no_lfe=False,
                trim_db=0.0, bit_depth=24, progress=None, log=print):
    """CUE-образ -> 5.1.

    mode='tracks': отдельные файлы '01 - Title.flac' (+ pregap следующего
    трека в конце предыдущего, конвенция EAC), 5.1-статистика на весь альбом.
    mode='image': один 5.1-файл + переписанный .cue (имя файла и расширение).
    Поддерживает и однофайловые образы, и разбитые на файлы (FILE на трек):
    все файлы склеиваются в один таймлайн, INDEX-времена каждого трека
    отсчитываются от начала своего файла и пересчитываются на общий таймлайн.
    Возвращает список созданных файлов.
    """
    cue = parse_cue(cue_path)
    audio_paths = find_cue_files(cue)
    tracks = cue['tracks']
    meta = cue['meta']
    os.makedirs(out_dir, exist_ok=True)

    n_files = len(audio_paths)
    album = (f'  |  альбом: «{meta.get("TITLE", "?")}"'
             f' - {meta.get("PERFORMER", "?")}' if meta.get('TITLE') else '')
    log(f'CUE: {cue_path}')
    if n_files == 1:
        log(f'Образ: {audio_paths[0]}  |  треков: {len(tracks)}' + album)
    else:
        log(f'Образ: {n_files} файл(а)  |  треков: {len(tracks)}' + album)

    # Читаем все файлы образа и склеиваем в один таймлайн: разложение
    # делается по всему альбому сразу, границы файлов/треков на него
    # не влияют (на стыках нет швов).
    parts, sr, nch = [], None, None
    for ap in audio_paths:
        d, s = read_audio(ap)
        if sr is None:
            sr, nch = s, d.shape[1]
        elif s != sr or d.shape[1] != nch:
            raise ValueError(f'Файлы образа несовместимы: "{ap}" '
                             f'[{s} Гц, {d.shape[1]} кан.] против '
                             f'[{sr} Гц, {nch} кан.]')
        parts.append(d)
    if nch > 2:
        raise ValueError(f'Образ должен быть стерео или моно, '
                         f'а в файлах {nch} каналов.')
    concat = parts[0] if n_files == 1 else np.concatenate(parts, axis=0)
    total = concat.shape[0]

    # Накопленные длины файлов: в сэмплах и в кадрах CUE (75/с)
    cum_samples = [0]
    for d in parts:
        cum_samples.append(cum_samples[-1] + d.shape[0])
    cum_frames = [int(round(c * 75 / sr)) for c in cum_samples]

    # Границы треков на общем таймлайне: INDEX 01 своего файла + сдвиг
    starts = []
    for t in tracks:
        fi = t['start_file_idx']
        s0 = cum_samples[fi] + int(round(t['start_frames'] * sr / 75.0))
        if not (cum_samples[fi] <= s0 < cum_samples[fi + 1]):
            raise ValueError(f'INDEX 01 трека {t["num"]} выходит за пределы '
                             f'своего файла (проверьте .cue)')
        starts.append(s0)
    ends = starts[1:] + [total]
    for i, t in enumerate(tracks):
        if not (0 <= starts[i] < ends[i] <= total):
            raise ValueError(f'Неверные границы трека {t["num"]} '
                             f'(проверьте INDEX в .cue)')

    src_name = audio_paths[0] if n_files == 1 \
        else f'{os.path.basename(cue_path)} (образ: {n_files} файл(а))'

    def st_progress(frac):
        return progress(0.85 * frac) if progress is not None else True

    tmp_out = os.path.join(out_dir, '.s51_album_tmp.flac')
    try:
        convert(src_name, tmp_out, p, no_lfe=no_lfe, trim_db=trim_db,
                bit_depth=bit_depth, progress=st_progress, log=log,
                data=concat, sr=sr)
        data, sr = sf.read(tmp_out, always_2d=True, dtype='float32')
    finally:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)

    made = []
    if mode == 'tracks':
        for i, t in enumerate(tracks):
            title = t['title'] or f'Трек {t["num"]:02d}'
            name = f'{t["num"]:02d} - {_sanitize(title)}.flac'
            path = os.path.join(out_dir, name)
            _write_audio(data[starts[i]:ends[i]], sr, path, bit_depth)
            made.append(path)
            dur = (ends[i] - starts[i]) / sr
            log(f'  [{t["num"]:02d}] {title[:60]:<60} {int(dur // 60)}:'
                f'{dur % 60:04.1f}')
            if progress is not None:
                if progress(0.85 + 0.15 * (i + 1) / len(tracks)) is False:
                    raise ConvertAborted()
    else:
        base = _sanitize(os.path.splitext(os.path.basename(cue_path))[0])
        audio_out = os.path.join(out_dir, base + '_51.flac')
        _write_audio(data, sr, audio_out, bit_depth)
        made.append(audio_out)
        lines = [f'FILE "{os.path.basename(audio_out)}" WAVE']
        if meta.get('PERFORMER'):
            lines.append(f'PERFORMER "{meta["PERFORMER"]}"')
        if meta.get('TITLE'):
            lines.append(f'TITLE "{meta["TITLE"]}"')
        for k, v in sorted(meta.items()):
            if k.startswith('REM_'):
                lines.append(f'REM {k[4:]} "{v}"' if v else f'REM {k[4:]}')
        for i, t in enumerate(tracks):
            lines.append(f'  TRACK {t["num"]:02d} AUDIO')
            if t['performer']:
                lines.append(f'    PERFORMER "{t["performer"]}"')
            lines.append(f'    TITLE "{t["title"]}"')
            # INDEX-времена пересчитываются на общий таймлайн склеенного
            # образа (для однофайлового cue сдвиг нулевой - как было)
            if t['pregap_file_idx'] is not None:
                pf = t['pregap_file_idx']
                g = cum_frames[pf] + t['pregap_frames']
                if cum_frames[pf] <= g <= cum_frames[pf + 1]:
                    lines.append(f'    INDEX 00 {_fmt_mmssff(g)}')
            g = cum_frames[t['start_file_idx']] + t['start_frames']
            lines.append(f'    INDEX 01 {_fmt_mmssff(g)}')
        cue_out = os.path.join(out_dir, base + '_51.cue')
        with open(cue_out, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        made.append(cue_out)
        log(f'  CUE обновлён: {cue_out}')
        if progress is not None:
            progress(1.0)
    return made


def main():
    ap = argparse.ArgumentParser(
        description='Stereo -> 5.1 апмикс (direct/ambient разложение); '
                    'поддерживает CUE-образы альбомов.')
    ap.add_argument('input', help='входной аудиофайл (стерео или моно) или .cue-образ')
    ap.add_argument('output', help='выходной 5.1 файл (.wav/.flac); для .cue - '
                                   'папка, куда положить результат')
    ap.add_argument('--cue-mode', choices=('tracks', 'image'), default='tracks',
                    help='для .cue-входа: tracks = нарезать на отдельные 5.1-треки '
                         '(по умолчанию), image = один 5.1-файл + обновлённый .cue')
    ap.add_argument('--preset', choices=sorted(PRESETS), default='music',
                    help='пресет: music (фронт честный, тылы деликатные) или '
                         'film (диалог в центр, тылы активнее)')
    ap.add_argument('--center', type=float, default=None,
                    help='доля околецентрового звука в FC, 0..1 (по умолчанию из пресета)')
    ap.add_argument('--center-width', type=float, default=None,
                    help='полуширина центра по панораме, 0..1')
    ap.add_argument('--front-amb', type=float, default=None,
                    help='доля ambient во фронте, 0..1')
    ap.add_argument('--surr', type=float, default=None,
                    help='уровень ambient в тылах, 0..1.5')
    ap.add_argument('--surr-db', type=float, default=None,
                    help='трим тылов, дБ')
    ap.add_argument('--surr-lpf', type=float, default=None,
                    help='ФНЧ тылов, Гц (0 = выкл)')
    ap.add_argument('--no-decor', action='store_true',
                    help='отключить декорреляцию тылов')
    ap.add_argument('--lfe-lpf', type=float, default=None,
                    help='ФНЧ LFE, Гц')
    ap.add_argument('--lfe-db', type=float, default=None,
                    help='трим LFE, дБ')
    ap.add_argument('--no-lfe', action='store_true', help='LFE = тишина')
    ap.add_argument('--smooth', type=float, default=0.60,
                    help='постоянная времени сглаживания оценок, сек '
                         '(дольше = чище разделение direct/ambient)')
    ap.add_argument('--window', type=int, choices=(2048, 4096, 8192), default=4096,
                    help='размер окна STFT (2048 = быстрее реакция, 8192 = '
                         'тоньше разрешение по частоте)')
    ap.add_argument('--trim-db', type=float, default=0.0,
                    help='выходной регулятор громкости, дБ (все 6 каналов)')
    ap.add_argument('--bit-depth', type=int, choices=(16, 24, 32), default=24,
                    help='битность выхода для WAV/FLAC (по умолчанию 24)')
    args = ap.parse_args()

    p = SimpleNamespace(**PRESETS[args.preset])
    p.smooth_tc = args.smooth
    p.window = args.window
    if args.center is not None: p.center_amount = np.clip(args.center, 0, 1)
    if args.center_width is not None: p.center_width = np.clip(args.center_width, 1e-3, 1)
    if args.front_amb is not None: p.front_amb = np.clip(args.front_amb, 0, 1)
    if args.surr is not None: p.surr_amount = np.clip(args.surr, 0, 1.5)
    if args.surr_db is not None: p.surr_gain_db = args.surr_db
    if args.surr_lpf is not None: p.surr_lpf = args.surr_lpf
    if args.lfe_lpf is not None: p.lfe_lpf = args.lfe_lpf
    if args.lfe_db is not None: p.lfe_gain_db = args.lfe_db
    if args.no_decor: p.decorrelate = False

    if args.input.lower().endswith('.cue'):
        if not os.path.isfile(args.input):
            raise SystemExit(f'Ошибка: не найден файл {args.input}')
        try:
            made = convert_cue(args.input, args.output, p, mode=args.cue_mode,
                               no_lfe=args.no_lfe, trim_db=args.trim_db,
                               bit_depth=args.bit_depth, log=print)
        except (ConvertAborted, ValueError, RuntimeError) as e:
            raise SystemExit(f'Ошибка: {e}')
        print(f'✔ Готово: {len(made)} файл(а) в «{args.output}»')
        return

    try:
        convert(args.input, args.output, p, no_lfe=args.no_lfe,
                trim_db=args.trim_db, bit_depth=args.bit_depth, log=print)
    except (ConvertAborted, ValueError, RuntimeError) as e:
        raise SystemExit(f'Ошибка: {e}')


if __name__ == '__main__':
    main()
