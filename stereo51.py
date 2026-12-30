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
"""
import argparse
import os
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
            bit_depth=24, progress=None, log=print):
    """Полный конвейер: чтение -> апмикс -> пост-обработка -> запись.

    p: объект с параметрами пресета (center_amount, center_width, front_amb,
       surr_amount, surr_lpf, surr_gain_db, decorrelate, lfe_lpf, lfe_gain_db,
       smooth_tc) + window.
    progress: callable(доля 0..1) -> bool (False = отменить).
    log: куда печатать (CLI - print, GUI - очередь в текстовое поле).
    Бросает ValueError/RuntimeError/ConvertAborted.
    """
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


def main():
    ap = argparse.ArgumentParser(
        description='Stereo -> 5.1 апмикс (direct/ambient разложение).')
    ap.add_argument('input', help='входной аудиофайл (стерео или моно)')
    ap.add_argument('output', help='выходной 5.1 файл (.wav или .flac)')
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

    try:
        convert(args.input, args.output, p, no_lfe=args.no_lfe,
                trim_db=args.trim_db, bit_depth=args.bit_depth, log=print)
    except (ConvertAborted, ValueError, RuntimeError) as e:
        raise SystemExit(f'Ошибка: {e}')


if __name__ == '__main__':
    main()
