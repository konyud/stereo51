#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stereo51 — графический интерфейс (tkinter).

Обёртка над convert()/convert_cue() из stereo51.py: выбор файлов и .cue-образов,
пресеты music/film, все настройки слайдерами, прогресс-бар, лог с RMS/peak
по каналам, отмена во время обработки. Конвертация идёт в фоновом потоке,
общение с GUI — через очередь (tkinter не потокобезопасен).
"""
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from types import SimpleNamespace

from stereo51 import PRESETS, ConvertAborted, convert, convert_cue

APP_TITLE = 'stereo51 — стерео → 5.1'
AUDIO_EXTS = [('.wav,flac,mp3,cue и др.', '*.wav;*.flac;*.mp3;*.ogg;*.aac;*.m4a;*.opus;*.wma;*.cue'),
              ('WAV', '*.wav'), ('FLAC', '*.flac'), ('MP3', '*.mp3'),
              ('CUE (образ альбома)', '*.cue'),
              ('Все файлы', '*.*')]


def default_output(inp, ext='.flac'):
    base, _ = os.path.splitext(inp)
    return base + '_51' + ext


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.minsize(760, 560)
        self.q = queue.Queue()
        self.cancel_ev = threading.Event()
        self.worker = None
        self._build_ui()
        self._apply_preset('music')
        self.after(100, self._poll)
        self.protocol('WM_DELETE_WINDOW', self._on_close)

    def _on_close(self):
        if self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno(
                    APP_TITLE,
                    'Конвертация ещё идёт. Прервать и закрыть программу?'):
                return
        self.destroy()

    # ---------- интерфейс ----------

    def _build_ui(self):
        pad = dict(padx=6, pady=3)
        main = ttk.Frame(self, padding=8)
        main.pack(fill='both', expand=True)

        # --- файлы ---
        ffiles = ttk.LabelFrame(main, text='Файлы', padding=6)
        ffiles.pack(fill='x', **pad)
        ttk.Label(ffiles, text='Вход:').grid(row=0, column=0, sticky='w')
        self.in_var = tk.StringVar()
        ttk.Entry(ffiles, textvariable=self.in_var).grid(
            row=0, column=1, sticky='we', padx=4)
        ttk.Button(ffiles, text='Обзор…', command=self.pick_in).grid(row=0, column=2)
        self.out_label = ttk.Label(ffiles, text='Выход:')
        self.out_label.grid(row=1, column=0, sticky='w')
        self.out_var = tk.StringVar()
        out_entry = ttk.Entry(ffiles, textvariable=self.out_var)
        out_entry.grid(row=1, column=1, sticky='we', padx=4)
        out_entry.bind('<FocusIn>', lambda e: self.on_out_edit())
        ttk.Button(ffiles, text='Обзор…', command=self.pick_out).grid(row=1, column=2)
        # --- режим для CUE-образов ---
        fcue = ttk.Frame(ffiles)
        fcue.grid(row=2, column=1, columnspan=2, sticky='w', pady=(2, 0))
        self.cue_frame = fcue
        self.cue_row_label = ttk.Label(ffiles, text='Режим CUE:')
        self.cue_row_label.grid(row=2, column=0, sticky='w')
        self.cue_mode_var = tk.StringVar(value='tracks')
        ttk.Radiobutton(fcue, text='нарезать на треки',
                        variable=self.cue_mode_var, value='tracks').pack(side='left')
        ttk.Radiobutton(fcue, text='один файл + CUE',
                        variable=self.cue_mode_var, value='image').pack(side='left', padx=(10, 0))
        self.cue_frame.grid_remove()
        self.cue_row_label.grid_remove()
        ffiles.columnconfigure(1, weight=1)
        self.in_var.trace_add('write', lambda *_: (self._sync_out(),
                                                   self._update_cue_ui()))

        # --- пресет + движок + выход ---
        fp = ttk.Frame(main)
        fp.pack(fill='x', **pad)
        ttk.Label(fp, text='Пресет:').pack(side='left')
        self.preset_var = tk.StringVar(value='music')
        cb = ttk.Combobox(fp, textvariable=self.preset_var, state='readonly',
                          values=sorted(PRESETS), width=8)
        cb.pack(side='left', padx=(2, 12))
        cb.bind('<<ComboboxSelected>>', lambda e: self._apply_preset())
        ttk.Label(fp, text='Окно STFT:').pack(side='left')
        self.window_var = tk.StringVar(value='4096')
        ttk.Combobox(fp, textvariable=self.window_var, state='readonly',
                     values=('2048', '4096', '8192'), width=6).pack(
            side='left', padx=(2, 12))
        ttk.Label(fp, text='Битность:').pack(side='left')
        self.bits_var = tk.StringVar(value='24')
        ttk.Combobox(fp, textvariable=self.bits_var, state='readonly',
                     values=('16', '24', '32'), width=4).pack(side='left', padx=2)

        # --- слайдеры настроек ---
        fset = ttk.LabelFrame(main, text='Настройки разложения', padding=6)
        fset.pack(fill='x', **pad)

        def slider(parent, label, frm, to, res, col, row, unit=''):
            # тройка "подпись-шкала-значение"; col=0 -> колонки 0-2, col=1 -> 3-5
            ttk.Label(parent, text=label).grid(row=row, column=col * 3,
                                               sticky='w', padx=(8, 2))
            var = tk.DoubleVar()
            s = ttk.Scale(parent, from_=frm, to=to, variable=var)
            s.grid(row=row, column=col * 3 + 1, sticky='we', padx=2)
            val = ttk.Label(parent, width=8, anchor='e')
            val.grid(row=row, column=col * 3 + 2, sticky='e', padx=(0, 8))
            def show(v=None):
                v = var.get()
                txt = f'{v:+.1f} дБ' if unit == 'дБ' else (
                    f'{int(v)} Гц' if unit == 'Гц' else f'{v:.2f}')
                val.config(text=txt)
            var.trace_add('write', lambda *a: show())
            parent.columnconfigure(col * 3 + 1, weight=1)
            return var

        r = 0
        self.center_var = slider(fset, 'Доля звука в центр FC', 0, 1, 0.05, 0, r)
        self.width_var = slider(fset, 'Ширина центра', 0.05, 1, 0.05, 1, r)
        r += 1
        self.famb_var = slider(fset, '«Зал» во фронте', 0, 1, 0.05, 0, r)
        self.surr_var = slider(fset, 'Кол-во «зала» в тылах', 0, 1.5, 0.05, 1, r)
        r += 1
        self.surrdb_var = slider(fset, 'Трим тылов', -12, 12, 0.5, 0, r, 'дБ')
        self.surrlpf_var = slider(fset, 'ФНЧ тылов', 2000, 16000, 500, 1, r, 'Гц')
        r += 1
        self.lfelpf_var = slider(fset, 'ФНЧ LFE', 60, 200, 5, 0, r, 'Гц')
        self.lfedb_var = slider(fset, 'Трим LFE', -12, 0, 0.5, 1, r, 'дБ')
        r += 1
        self.smooth_var = slider(fset, 'Сглаживание, с', 0.1, 2.0, 0.05, 0, r)
        self.trim_var = slider(fset, 'Общий трим, дБ', -12, 12, 0.5, 1, r, 'дБ')

        # --- чекбоксы ---
        fchk = ttk.Frame(main)
        fchk.pack(fill='x', **pad)
        self.decor_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(fchk, text='Декорреляция тылов',
                        variable=self.decor_var).pack(side='left', padx=8)
        self.lfe_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(fchk, text='Канал LFE (сабвуфер)',
                        variable=self.lfe_var).pack(side='left', padx=8)

        # --- запуск ---
        frank = ttk.Frame(main)
        frank.pack(fill='x', **pad)
        self.start_btn = ttk.Button(frank, text='▶ Старт', command=self.start)
        self.start_btn.pack(side='left', padx=(0, 8))
        self.cancel_btn = ttk.Button(frank, text='✕ Отмена', command=self.cancel,
                                     state='disabled')
        self.cancel_btn.pack(side='left')
        self.pb = ttk.Progressbar(frank, mode='determinate', maximum=100)
        self.pb.pack(side='left', fill='x', expand=True, padx=8)
        self.status_var = tk.StringVar(value='Выберите входной файл')
        ttk.Label(frank, textvariable=self.status_var, width=28, anchor='e').pack(
            side='left')

        # --- лог ---
        self.log = scrolledtext.ScrolledText(main, height=10, state='disabled',
                                             font=('Consolas', 9))
        self.log.pack(fill='both', expand=True, **pad)

    # ---------- обработчики ----------

    def pick_in(self):
        p = filedialog.askopenfilename(title='Входной стерео/моно файл или .cue',
                                       filetypes=AUDIO_EXTS)
        if p:
            self.in_var.set(p)
            self._sync_out(force=True)

    def pick_out(self):
        if self._is_cue():
            p = filedialog.askdirectory(title='Папка для 5.1-файлов')
            if p:
                self.out_var.set(p)
            return
        p = filedialog.asksaveasfilename(
            title='Куда сохранить 5.1',
            defaultextension='.flac',
            initialfile=os.path.basename(self.out_var.get() or 'out_51.flac'),
            filetypes=[('FLAC', '*.flac'), ('WAV', '*.wav')])
        if p:
            self.out_var.set(p)

    def _is_cue(self):
        return self.in_var.get().strip().lower().endswith('.cue')

    def _update_cue_ui(self):
        cue = self._is_cue()
        self.out_label.config(text='Папка:' if cue else 'Выход:')
        if cue:
            self.cue_frame.grid()
            self.cue_row_label.grid()
        else:
            self.cue_frame.grid_remove()
            self.cue_row_label.grid_remove()

    def _sync_out(self, force=False):
        """Обновляет путь выхода, пока пользователь не поменял его сам."""
        if not force and getattr(self, '_out_touched', False):
            return
        inp = self.in_var.get()
        if not inp:
            return
        if inp.lower().endswith('.cue'):
            self.out_var.set(os.path.splitext(inp)[0] + '_51')
        else:
            ext = '.wav' if inp.lower().endswith('.wav') else '.flac'
            self.out_var.set(default_output(inp, ext))

    def on_out_edit(self):
        self._out_touched = True

    def _apply_preset(self, name=None):
        name = name or self.preset_var.get()
        pr = PRESETS[name]
        self.center_var.set(pr['center_amount'])
        self.width_var.set(pr['center_width'])
        self.famb_var.set(pr['front_amb'])
        self.surr_var.set(pr['surr_amount'])
        self.surrdb_var.set(pr['surr_gain_db'])
        self.surrlpf_var.set(pr['surr_lpf'])
        self.lfelpf_var.set(pr['lfe_lpf'])
        self.lfedb_var.set(pr['lfe_gain_db'])
        self.smooth_var.set(0.60)
        self.decor_var.set(pr['decorrelate'])
        self.lfe_var.set(True)
        self.log_line(f'Пресет «{name}»: '
                      + ('фронт честный, диалог мягко в центре, тылы деликатные'
                         if name == 'music' else
                         'диалог заметно в центре, тылы активнее и темнее'))

    def log_line(self, msg):
        self.log.config(state='normal')
        self.log.insert('end', msg + '\n')
        self.log.see('end')
        self.log.config(state='disabled')

    # ---------- конвертация ----------

    def _params(self):
        p = SimpleNamespace(
            center_amount=float(self.center_var.get()),
            center_width=float(self.width_var.get()),
            front_amb=float(self.famb_var.get()),
            surr_amount=float(self.surr_var.get()),
            surr_lpf=int(self.surrlpf_var.get()),
            surr_gain_db=float(self.surrdb_var.get()),
            decorrelate=bool(self.decor_var.get()),
            lfe_lpf=int(self.lfelpf_var.get()),
            lfe_gain_db=float(self.lfedb_var.get()),
            smooth_tc=float(self.smooth_var.get()),
            window=int(self.window_var.get()),
        )
        return p

    def start(self):
        inp, outp = self.in_var.get().strip(), self.out_var.get().strip()
        if not inp or not os.path.isfile(inp):
            messagebox.showerror(APP_TITLE, 'Выберите существующий входной файл.')
            return
        if not outp:
            messagebox.showerror(APP_TITLE, 'Укажите путь для выходного файла.')
            return
        self.log_line('')
        self.log_line('=' * 60)
        self.cancel_ev.clear()
        self.start_btn.config(state='disabled')
        self.cancel_btn.config(state='normal')
        self.pb['value'] = 0
        self.status_var.set('Обработка…')
        p = self._params()
        no_lfe = not self.lfe_var.get()
        bits = int(self.bits_var.get())

        def progress(frac):
            self.q.put(('progress', frac))
            return not self.cancel_ev.is_set()

        def log(msg):
            self.q.put(('log', msg))

        def run():
            try:
                if inp.lower().endswith('.cue'):
                    made = convert_cue(inp, outp, p,
                                       mode=self.cue_mode_var.get(),
                                       no_lfe=no_lfe, bit_depth=bits,
                                       progress=progress, log=log)
                    self.q.put(('done', f'{len(made)} файл(ов) → {outp}'))
                else:
                    convert(inp, outp, p, no_lfe=no_lfe, bit_depth=bits,
                            progress=progress, log=log)
                    self.q.put(('done', outp))
            except ConvertAborted:
                self.q.put(('status', 'Отменено'))
            except Exception as e:
                self.q.put(('error', str(e)))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def cancel(self):
        self.cancel_ev.set()
        self.status_var.set('Отмена…')

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == 'log':
                    self.log_line(val)
                elif kind == 'progress':
                    self.pb['value'] = int(val * 100)
                elif kind == 'status':
                    self.status_var.set(val)
                    self._finish()
                elif kind == 'done':
                    self.pb['value'] = 100
                    self.status_var.set('Готово')
                    self._finish()
                    self.log_line(f'✔ Готово: {val}')
                elif kind == 'error':
                    self.status_var.set('Ошибка')
                    self._finish()
                    self.log_line(f'✖ Ошибка: {val}')
                    messagebox.showerror(APP_TITLE, val)
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self):
        self.start_btn.config(state='normal')
        self.cancel_btn.config(state='disabled')


def main():
    App().mainloop()


if __name__ == '__main__':
    main()
