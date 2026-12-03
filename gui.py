"""Desktop GUI for the English word generator.

    python gui.py

Runs the same Rules / Traversal / Evaluation pipeline as generate.py, with a
live fitness chart, a results table with per-word details, a rule checker for
any word you type, and a browser for every word the search evaluated.
"""
import argparse
import os
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import rules
import traversal
from evaluation import make_judge
from generate import select_finalists, write_log
from ipa import to_ipa
from phonotactics import syllabified_ipa

FONT = "Segoe UI"
CHECK_LABELS = {
    "novel": "Not an existing English word",
    "indivisible": "Indivisible (no affix, compound or blend)",
    "independent": "Stands alone (not a bound form)",
    "phonotactic": "Phonotactically well-formed",
    "open_class": "Open lexical class",
    "productive": "Takes inflections cleanly",
}
HUMAN_BATCH = 8  # most words a person rates per generation
PRESETS = {"human": (12, 6), "llm": (40, 15), "sound": (40, 15)}  # population, generations
SERIES = [("best_fitness", "best fitness", "#1f6feb"),
          ("mean_fitness", "mean fitness", "#8b949e"),
          ("valid_frac", "share valid", "#2da44e"),
          ("exploration", "exploration", "#d4a72c")]


class StopRequested(Exception):
    pass


class GUIHumanJudge:
    """Human judge that asks for ratings in a dialog on the GUI thread."""

    def __init__(self, app, concept, pos):
        self.app, self.concept, self.pos, self.calls = app, concept, pos, 0

    def score(self, words):
        self.calls += 1
        done = threading.Event()
        box = {}
        self.app.events.put(("rate", words, box, done))
        while not done.wait(0.2):
            if self.app.stop_flag.is_set():
                raise StopRequested()
        return {w: (box.get(w, 5) / 10, f"human: {box.get(w, 5):g}/10", self.pos) for w in words}


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker = None
        self.history = []
        self.finalists = []
        self.state = None
        self.args = None
        self.judge = None
        self.seconds = 0.0

        root.title("Word Coiner — new English free morphemes")
        # Scale pixel sizes to the display's DPI (tk scaling is 1.333 at 96 dpi).
        self.f = f = max(1.0, float(root.tk.call("tk", "scaling")) / 1.333)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(int(1320 * f), int(sw * 0.94)), min(int(860 * f), int(sh * 0.88))
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        root.minsize(int(1000 * f), int(640 * f))
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Treeview", rowheight=int(24 * f), font=(FONT, 10))
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"))
        style.configure("Big.TLabel", font=(FONT, 26, "bold"))
        style.configure("IPA.TLabel", font=(FONT, 14), foreground="#57606a")
        style.configure("H.TLabel", font=(FONT, 11, "bold"))
        style.configure("Accent.TButton", font=(FONT, 11, "bold"))

        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.tab_gen = ttk.Frame(nb)
        self.tab_check = ttk.Frame(nb)
        self.tab_archive = ttk.Frame(nb)
        self.tab_report = ttk.Frame(nb)
        nb.add(self.tab_gen, text="  Generate  ")
        nb.add(self.tab_check, text="  Check a word  ")
        nb.add(self.tab_archive, text="  All evaluated words  ")
        nb.add(self.tab_report, text="  Exploration report  ")
        self.notebook = nb
        self.log_path = None
        self._build_generate()
        self._build_checker()
        self._build_archive()
        self._build_report()
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ layout

    def _build_generate(self):
        left = ttk.Frame(self.tab_gen, padding=10)
        left.pack(side="left", fill="y")
        right = ttk.Frame(self.tab_gen, padding=(0, 10, 10, 10))
        right.pack(side="left", fill="both", expand=True)

        ttk.Label(left, text="Concept", style="H.TLabel").pack(anchor="w")
        self.concept = tk.Text(left, width=34, height=4, wrap="word", font=(FONT, 11))
        self.concept.insert("1.0", "the smell of rain on dry earth")
        self.concept.pack(anchor="w", pady=(2, 10))

        form = ttk.Frame(left)
        form.pack(anchor="w", fill="x")
        self.v = {
            "judge": tk.StringVar(value="human"),
            "pos": tk.StringVar(value="any"),
            "generations": tk.IntVar(value=6),
            "population": tk.IntVar(value=12),
            "w_fit": tk.DoubleVar(value=0.7),
            "min_pron": tk.DoubleVar(value=rules.DEFAULT_MIN_PRON),
            "effort": tk.StringVar(value="low"),
            "top": tk.IntVar(value=10),
            "min_distance": tk.IntVar(value=2),
            "seed": tk.StringVar(value=""),
            "dict_api": tk.BooleanVar(value=True),
            "api_key": tk.StringVar(value=""),
        }
        rows = [
            ("Judge", ttk.Combobox(form, textvariable=self.v["judge"], state="readonly", width=14,
                                   values=["llm", "sound", "human"])),
            ("Part of speech", ttk.Combobox(form, textvariable=self.v["pos"], state="readonly", width=14,
                                            values=["any", "noun", "verb", "adjective", "adverb"])),
            ("Generations", ttk.Spinbox(form, textvariable=self.v["generations"], from_=1, to=200, width=8)),
            ("Population", ttk.Spinbox(form, textvariable=self.v["population"], from_=6, to=400, width=8)),
            ("Min pronounceability", ttk.Spinbox(form, textvariable=self.v["min_pron"], from_=-4.5, to=-2.0,
                                                 increment=0.1, width=8)),
            ("LLM effort", ttk.Combobox(form, textvariable=self.v["effort"], state="readonly", width=14,
                                        values=["low", "medium", "high"])),
            ("Words to show", ttk.Spinbox(form, textvariable=self.v["top"], from_=1, to=50, width=8)),
            ("Min edit distance", ttk.Spinbox(form, textvariable=self.v["min_distance"], from_=0, to=6, width=8)),
            ("Random seed", ttk.Entry(form, textvariable=self.v["seed"], width=10)),
        ]
        for i, (label, widget) in enumerate(rows):
            ttk.Label(form, text=label).grid(row=i, column=0, sticky="w", pady=3, padx=(0, 10))
            widget.grid(row=i, column=1, sticky="w", pady=3)
        r = len(rows)
        rows[0][1].bind("<<ComboboxSelected>>", lambda _: self._judge_changed())
        ttk.Label(form, text="Fit vs pronounceability").grid(row=r, column=0, sticky="w", pady=3)
        wf = ttk.Frame(form)
        wf.grid(row=r, column=1, sticky="w")
        self.wfit_label = ttk.Label(wf, width=4)
        ttk.Scale(wf, from_=0, to=1, variable=self.v["w_fit"], length=110,
                  command=lambda _=None: self.wfit_label.config(text=f"{self.v['w_fit'].get():.2f}")).pack(side="left")
        self.wfit_label.pack(side="left", padx=4)
        self.wfit_label.config(text="0.70")
        ttk.Checkbutton(form, text="Verify with online dictionary", variable=self.v["dict_api"]).grid(
            row=r + 1, column=0, columnspan=2, sticky="w", pady=(8, 3))

        self.key_frame = ttk.Frame(left)
        ttk.Label(self.key_frame, text="Anthropic API key (this session only)").pack(anchor="w")
        ttk.Entry(self.key_frame, textvariable=self.v["api_key"], show="•", width=36).pack(anchor="w")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            self.key_frame.pack(anchor="w", pady=(10, 0))

        btns = ttk.Frame(left)
        btns.pack(anchor="w", pady=(16, 0), fill="x")
        self.run_btn = ttk.Button(btns, text="Generate words", style="Accent.TButton", command=self.start)
        self.run_btn.pack(side="left", ipadx=8, ipady=4)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8, ipady=4)

        self.progress = ttk.Progressbar(left, length=int(260 * self.f), mode="determinate")
        self.progress.pack(anchor="w", pady=(14, 2))
        self.status = ttk.Label(left, text=f"Human judge: each generation you rate up to {HUMAN_BATCH} new words.", wraplength=int(270 * self.f), foreground="#57606a")
        self.status.pack(anchor="w")

        # Right: chart, results, details.
        top = ttk.Frame(right)
        top.pack(fill="x")
        self.chart = tk.Canvas(top, height=int(190 * self.f), bg="white", highlightthickness=1, highlightbackground="#d0d7de")
        self.chart.pack(fill="x")
        self.chart.bind("<Configure>", lambda e: self._draw_chart())

        mid = ttk.Panedwindow(right, orient="horizontal")
        mid.pack(fill="both", expand=True, pady=(10, 0))
        table_frame = ttk.Frame(mid)
        cols = ("rank", "word", "ipa", "pos", "fit", "pron", "fitness", "human")
        heads = ("#", "Word", "IPA (approx.)", "POS", "Fit", "Pron.", "Fitness", "You")
        widths = (30, 100, 130, 70, 44, 44, 58, 40)
        self.table = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        for c, h, w in zip(cols, heads, widths):
            self.table.heading(c, text=h)
            self.table.column(c, width=int(w * self.f), stretch=c in ("word", "ipa"),
                              anchor="w" if c in ("word", "ipa", "pos", "dict") else "center")
        sb = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set)
        self.table.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.table.bind("<<TreeviewSelect>>", lambda e: self._show_detail())
        self.table.bind("<Double-1>", lambda e: self._copy_selected())
        mid.add(table_frame, weight=1)

        self.detail = ttk.Frame(mid, padding=(12, 0, 0, 0), width=int(380 * self.f))
        mid.add(self.detail, weight=0)
        self.detail.pack_propagate(False)
        self.wrap = int(360 * self.f)
        self._detail_placeholder()

    def _judge_changed(self):
        """Switch population/generations to sensible values for the chosen judge,
        unless the user has changed them from another judge's preset."""
        cur = (int(self.v["population"].get()), int(self.v["generations"].get()))
        if cur in PRESETS.values():
            pop, gens = PRESETS[self.v["judge"].get()]
            self.v["population"].set(pop)
            self.v["generations"].set(gens)
        if self.v["judge"].get() == "human":
            self.status.config(text=f"Human judge: each generation you rate up to {HUMAN_BATCH} new words.")
        else:
            self.status.config(text="Ready.")

    def _build_checker(self):
        f = ttk.Frame(self.tab_check, padding=16)
        f.pack(fill="both", expand=True)
        row = ttk.Frame(f)
        row.pack(anchor="w")
        ttk.Label(row, text="Word").pack(side="left")
        self.check_word = tk.StringVar(value="glorp")
        e = ttk.Entry(row, textvariable=self.check_word, width=20, font=(FONT, 12))
        e.pack(side="left", padx=8)
        e.bind("<Return>", lambda _: self._run_check())
        ttk.Label(row, text="as").pack(side="left")
        self.check_pos = tk.StringVar(value="any")
        ttk.Combobox(row, textvariable=self.check_pos, state="readonly", width=10,
                     values=["any", "noun", "verb", "adjective", "adverb"]).pack(side="left", padx=8)
        ttk.Button(row, text="Check", command=self._run_check).pack(side="left")
        self.check_out = ttk.Frame(f, padding=(0, 16, 0, 0))
        self.check_out.pack(fill="both", expand=True, anchor="w")
        self._run_check()

    def _build_archive(self):
        f = ttk.Frame(self.tab_archive, padding=10)
        f.pack(fill="both", expand=True)
        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(0, 6))
        self.arch_valid_only = tk.BooleanVar(value=False)
        self.arch_filter = tk.StringVar()
        ttk.Checkbutton(bar, text="Valid words only", variable=self.arch_valid_only,
                        command=self._fill_archive).pack(side="left")
        ttk.Label(bar, text="   Search").pack(side="left")
        ent = ttk.Entry(bar, textvariable=self.arch_filter, width=18)
        ent.pack(side="left", padx=6)
        ent.bind("<KeyRelease>", lambda _: self._fill_archive())
        self.arch_count = ttk.Label(bar, foreground="#57606a")
        self.arch_count.pack(side="left", padx=12)
        cols = ("word", "gen", "origin", "valid", "pron", "fit", "fitness", "why")
        heads = ("Word", "Gen.", "Made by ← from", "Valid", "Pron. (log-lik)", "Fit", "Fitness",
                 "Failed rules / judge reason")
        widths = (110, 44, 230, 46, 96, 46, 64, 560)
        tf = ttk.Frame(f)
        tf.pack(fill="both", expand=True)
        self.arch = ttk.Treeview(tf, columns=cols, show="headings")
        for c, h, w in zip(cols, heads, widths):
            self.arch.heading(c, text=h, command=lambda c=c: self._sort_archive(c))
            self.arch.column(c, width=int(w * self.f), anchor="w" if c in ("word", "why", "origin") else "center", stretch=(c == "why"))
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.arch.yview)
        self.arch.configure(yscrollcommand=sb.set)
        self.arch.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.arch.tag_configure("bad", foreground="#8c959f")
        self._arch_sort = ("fitness", True)

    def _build_report(self):
        f = ttk.Frame(self.tab_report, padding=10)
        f.pack(fill="both", expand=True)
        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(0, 6))
        self.report_label = ttk.Label(bar, text="Each run writes an exploration report here and to runs/.",
                                      foreground="#57606a")
        self.report_label.pack(side="left")
        ttk.Button(bar, text="Open runs folder", command=lambda: self._open(Path("runs").resolve())).pack(side="right")
        self.report_btn = ttk.Button(bar, text="Open report file", state="disabled",
                                     command=lambda: self._open(self.log_path.with_suffix(".md")))
        self.report_btn.pack(side="right", padx=6)
        tf = ttk.Frame(f)
        tf.pack(fill="both", expand=True)
        self.report_text = tk.Text(tf, wrap="none", font=("Consolas", 10), padx=10, pady=8)
        ys = ttk.Scrollbar(tf, orient="vertical", command=self.report_text.yview)
        xs = ttk.Scrollbar(tf, orient="horizontal", command=self.report_text.xview)
        self.report_text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set, state="disabled")
        self.report_text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        tf.rowconfigure(0, weight=1)
        tf.columnconfigure(0, weight=1)
        self.report_text.tag_configure("h1", font=(FONT, 16, "bold"))
        self.report_text.tag_configure("h2", font=(FONT, 13, "bold"), spacing1=10)
        self.report_text.tag_configure("h3", font=(FONT, 11, "bold"), spacing1=6)

    def _show_report(self):
        if not self.log_path:
            return
        md = self.log_path.with_suffix(".md")
        text = md.read_text(encoding="utf-8") if md.exists() else "(no report)"
        t = self.report_text
        t.configure(state="normal")
        t.delete("1.0", "end")
        for line in text.splitlines():
            tag = ("h1" if line.startswith("# ") else "h2" if line.startswith("## ")
                   else "h3" if line.startswith("### ") else None)
            t.insert("end", line.lstrip("# ") + "\n" if tag else line + "\n", tag or ())
        t.configure(state="disabled")
        self.report_label.config(text=str(md))
        self.report_btn.config(state="normal")

    @staticmethod
    def _open(path):
        try:
            os.startfile(path)
        except (AttributeError, OSError) as e:
            messagebox.showinfo("Open", f"{path}\n\n{e}")

    # ------------------------------------------------------------------- run

    def _make_args(self):
        concept = self.concept.get("1.0", "end").strip()
        if not concept:
            raise ValueError("Enter a concept first.")
        seed = self.v["seed"].get().strip()
        return argparse.Namespace(
            concept=concept, judge=self.v["judge"].get(), pos=self.v["pos"].get(),
            generations=int(self.v["generations"].get()), population=int(self.v["population"].get()),
            w_fit=round(float(self.v["w_fit"].get()), 2), min_pron=float(self.v["min_pron"].get()),
            effort=self.v["effort"].get(), top=int(self.v["top"].get()),
            min_distance=int(self.v["min_distance"].get()), seed=int(seed) if seed else None,
            no_dictionary_api=not self.v["dict_api"].get(), human_final=False)

    def start(self):
        try:
            args = self._make_args()
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("Check the settings", str(e))
            return
        if args.judge == "llm":
            key = self.v["api_key"].get().strip()
            if key:
                os.environ["ANTHROPIC_API_KEY"] = key
            if not os.environ.get("ANTHROPIC_API_KEY"):
                messagebox.showerror("API key needed",
                                     "The LLM judge needs an Anthropic API key. Paste one in the key field, "
                                     "or choose the 'sound' judge to run without one.")
                return
        self.rate_round = 0
        self.args = args
        self.history, self.finalists, self.state = [], [], None
        self.table.delete(*self.table.get_children())
        self._detail_placeholder()
        self._draw_chart()
        self.stop_flag.clear()
        self.progress.config(maximum=args.generations + 1, value=0)
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.config(text="Building the first population…")
        self.worker = threading.Thread(target=self._work, args=(args,), daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_flag.set()
        self.status.config(text="Stopping after this generation…")

    def _work(self, args):
        try:
            if args.judge == "human":
                judge = GUIHumanJudge(self, args.concept, args.pos)
            else:
                judge = make_judge(args.judge, args.concept, pos=args.pos, effort=args.effort)
            cfg = traversal.GAConfig(population=args.population, generations=args.generations,
                                     w_fit=args.w_fit, pos=args.pos, min_pron=args.min_pron, seed=args.seed)
            if args.judge == "human":
                cfg.max_judge_batch = HUMAN_BATCH
                cfg.elite = 2
            t0 = time.time()
            state = traversal.run(args.concept, judge, cfg,
                                  on_generation=lambda log: self.events.put(("gen", log)),
                                  should_stop=self.stop_flag.is_set)
            self.events.put(("status", "Verifying finalists…"))
            finalists = select_finalists(
                state, args, on_check=lambda w: self.events.put(("status", f"Looking up “{w}” online…")))
            seconds = time.time() - t0
            out = write_log(state, args, finalists, judge, seconds)
            self.events.put(("done", state, finalists, judge, seconds, out))
        except StopRequested:
            self.events.put(("stopped",))
        except Exception as e:  # surface any failure in the GUI
            self.events.put(("error", f"{type(e).__name__}: {e}"))

    def _poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "gen":
                    log = ev[1]
                    log["valid_frac"] = log["valid_in_population"] / max(1, log["population"])
                    self.history.append(log)
                    self.progress.config(value=log["generation"] + 1)
                    self.status.config(
                        text=f"Generation {log['generation']} of {self.args.generations}: "
                             f"{log['valid_in_population']}/{log['population']} valid, "
                             f"{log['archive_size']} words tried, {log['judge_calls']} judge calls. "
                             f"Next: {log.get('next_plan', '')}")
                    self._draw_chart()
                    self._fill_live(log["top"])
                elif kind == "status":
                    self.status.config(text=ev[1])
                elif kind == "rate":
                    self._rate_dialog(*ev[1:])
                elif kind == "done":
                    _, self.state, self.finalists, self.judge, self.seconds, out = ev
                    self.log_path = out
                    self._finish(f"Done in {self.seconds:.1f}s: {len(self.state.archive)} words evaluated, "
                                 f"{self.judge.calls} judge calls. Report: {out.with_suffix('.md').name} "
                                 f"(see the Exploration report tab)")
                    self._fill_results()
                    self._fill_archive()
                    self._show_report()
                elif kind == "stopped":
                    self._finish("Stopped.")
                elif kind == "error":
                    self._finish("Failed.")
                    messagebox.showerror("Run failed", ev[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _finish(self, msg):
        self.status.config(text=msg)
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    # --------------------------------------------------------------- results

    def _fill_live(self, top):
        self.table.delete(*self.table.get_children())
        for i, (w, fit) in enumerate(top, 1):
            self.table.insert("", "end", iid=f"live-{w}",
                              values=(i, w, to_ipa(w), "searching…", "", "", f"{fit:.3f}", ""))

    def _score(self, c):
        h = getattr(c, "human", None)
        return c.fitness if h is None else 0.5 * c.fitness + 0.5 * h

    def _fill_results(self):
        self.finalists.sort(key=lambda x: -self._score(x[0]))
        self.table.delete(*self.table.get_children())
        for i, (c, status) in enumerate(self.finalists, 1):
            h = getattr(c, "human", None)
            self.table.insert("", "end", iid=c.word, values=(
                i, c.word, syllabified_ipa(c.word), c.pos or "", f"{c.fit:.2f}", f"{c.rules.pron:.2f}",
                f"{c.fitness:.3f}", "" if h is None else f"{h * 10:g}"))
        if self.finalists:
            self.table.selection_set(self.finalists[0][0].word)

    def _selected(self):
        sel = self.table.selection()
        if not sel:
            return None
        return next(((c, s) for c, s in self.finalists if c.word == sel[0]), None)

    def _copy_selected(self):
        sel = self.table.selection()
        if sel:
            word = self.table.item(sel[0])["values"][1]
            self.root.clipboard_clear()
            self.root.clipboard_append(word)
            self.status.config(text=f"Copied “{word}” to the clipboard.")

    def _detail_placeholder(self):
        for w in self.detail.winfo_children():
            w.destroy()
        ttk.Label(self.detail, text="Select a word to see its details.\nDouble-click a word to copy it.",
                  foreground="#57606a").pack(anchor="w", pady=20)

    def _show_detail(self):
        item = self._selected()
        if not item:
            return
        c, status = item
        d = self.detail
        for w in d.winfo_children():
            w.destroy()
        ttk.Label(d, text=c.word, style="Big.TLabel").pack(anchor="w")
        ttk.Label(d, text=f"{syllabified_ipa(c.word)}   {c.pos or ''}", style="IPA.TLabel").pack(anchor="w")
        ttk.Label(d, text=c.reason or "", wraplength=self.wrap, font=(FONT, 10, "italic")).pack(anchor="w", pady=(8, 8))
        if c.rules.forms:
            forms = "   ".join(f"{k}: {v}" for k, v in c.rules.forms.items())
            ttk.Label(d, text="Inflected forms", style="H.TLabel").pack(anchor="w")
            ttk.Label(d, text=forms, wraplength=self.wrap).pack(anchor="w", pady=(0, 8))
        ttk.Label(d, text="Free-morpheme rules", style="H.TLabel").pack(anchor="w")
        for k, ok in c.rules.checks.items():
            ttk.Label(d, text=f"{'✓' if ok else '✗'}  {CHECK_LABELS[k]}",
                      foreground="#1a7f37" if ok else "#cf222e").pack(anchor="w")
        ttk.Label(d, text=f"Online dictionary: {status}", foreground="#57606a").pack(anchor="w", pady=(4, 10))
        stats = (f"Concept fit {c.fit:.2f}   ·   pronounceability {c.rules.pron:.2f} "
                 f"(log-lik {c.rules.pron_raw:.2f})   ·   fitness {c.fitness:.3f}")
        ttk.Label(d, text=stats, foreground="#57606a", wraplength=self.wrap).pack(anchor="w")

        ttk.Label(d, text="Your rating", style="H.TLabel").pack(anchor="w", pady=(14, 0))
        rate = ttk.Frame(d)
        rate.pack(anchor="w")
        h = getattr(c, "human", None)
        var = tk.DoubleVar(value=5 if h is None else h * 10)
        lbl = ttk.Label(rate, width=4, text=f"{var.get():.0f}")
        ttk.Scale(rate, from_=0, to=10, variable=var, length=180,
                  command=lambda _=None: lbl.config(text=f"{var.get():.0f}")).pack(side="left")
        lbl.pack(side="left", padx=6)

        def apply():
            c.human = round(var.get()) / 10
            word = c.word
            self._fill_results()
            self.table.selection_set(word)
            self.table.see(word)
            if self.state:
                write_log(self.state, self.args, self.finalists, self.judge, self.seconds)
                self._show_report()
                self.status.config(text=f"Rated “{word}” {c.human * 10:g}/10; ranking and log updated.")

        ttk.Button(rate, text="Rate & re-rank", command=apply).pack(side="left", padx=6)
        ttk.Label(d, text="Rated words rank by the average of fitness and your rating.",
                  foreground="#57606a").pack(anchor="w", pady=(2, 0))

    def _rate_dialog(self, words, box, done):
        self.rate_round = getattr(self, "rate_round", 0) + 1
        win = tk.Toplevel(self.root)
        win.title(f"Rate words — round {self.rate_round}")
        win.transient(self.root)
        win.grab_set()
        head = ttk.Frame(win, padding=(14, 12, 14, 4))
        head.pack(fill="x")
        ttk.Label(head, text=f"Round {self.rate_round}: how well does each word fit the concept?",
                  style="H.TLabel").pack(anchor="w")
        ttk.Label(head, text=f"“{self.args.concept}”", font=(FONT, 12, "italic"),
                  wraplength=int(620 * self.f)).pack(anchor="w", pady=(2, 0))
        plan = self.history[-1].get("next_plan") if self.history else None
        if plan and self.rate_round > 1:
            explore = self.history[-1].get("next_exploration", 0.5)
            mode = ("These words are deliberately different from what you've seen."
                    if explore >= 0.7 else
                    "These are variations on words you liked." if explore <= 0.3 else
                    "A mix of variations and new directions.")
            ttk.Label(head, text=f"Last round: {plan}. {mode}", foreground="#9a6700",
                      wraplength=int(620 * self.f)).pack(anchor="w", pady=(4, 0))
        ttk.Label(head, text="0 = no fit, 10 = perfect. Words you leave unrated count as 5. "
                             "Low scores push the search somewhere new; high scores make it refine.",
                  foreground="#57606a", wraplength=int(620 * self.f)).pack(anchor="w", pady=(4, 0))
        frame = ttk.Frame(win, padding=(14, 6, 14, 6))
        frame.pack(fill="both")
        vars_ = {}
        for i, w in enumerate(words):
            ttk.Label(frame, text=w, font=(FONT, 13, "bold")).grid(row=i, column=0, sticky="w", padx=(0, 12), pady=4)
            ttk.Label(frame, text=syllabified_ipa(w), style="IPA.TLabel").grid(row=i, column=1, sticky="w", padx=(0, 12))
            vars_[w] = tk.IntVar(value=-1)
            row = ttk.Frame(frame)
            row.grid(row=i, column=2, sticky="w")
            for n in range(11):
                tk.Radiobutton(row, text=str(n), value=n, variable=vars_[w], indicatoron=0, width=3,
                               font=(FONT, 10), relief="groove", bg="white", activebackground="#ddf4ff",
                               selectcolor="#1f6feb" if n >= 7 else "#54aeff" if n >= 4 else "#b6e3ff",
                               cursor="hand2").pack(side="left", padx=1, ipady=2)

        def submit(finish=False):
            for w, v in vars_.items():
                box[w] = v.get() if v.get() >= 0 else 5
            if finish:
                self.stop()
            win.destroy()
            done.set()

        btns = ttk.Frame(win, padding=(14, 4, 14, 12))
        btns.pack(fill="x")
        ttk.Button(btns, text="Submit ratings", style="Accent.TButton",
                   command=submit).pack(side="left", ipadx=6, ipady=2)
        ttk.Button(btns, text="Submit & finish search",
                   command=lambda: submit(finish=True)).pack(side="left", padx=8, ipady=2)
        win.bind("<Return>", lambda _: submit())
        win.protocol("WM_DELETE_WINDOW", submit)
        win.update_idletasks()  # centre over the main window
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 3
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

    # ----------------------------------------------------------------- chart

    def _draw_chart(self):
        cv = self.chart
        cv.delete("all")
        W, H = cv.winfo_width(), cv.winfo_height()
        if W < 50:
            return
        k = self.f
        L, R, T, B = int(40 * k), int(140 * k), int(14 * k), int(40 * k)
        pw, ph = W - L - R, H - T - B
        for y in (0, 0.25, 0.5, 0.75, 1.0):
            yy = T + ph * (1 - y)
            cv.create_line(L, yy, L + pw, yy, fill="#eaeef2")
            cv.create_text(L - 6, yy, text=f"{y:g}", anchor="e", fill="#57606a", font=(FONT, 8))
        n = max(len(self.history), 2)
        gens = (self.args.generations if self.args else 15) + 1
        span = max(gens - 1, n - 1, 1)
        cv.create_text(L + pw / 2, H - 9 * k, text="generation", fill="#57606a", font=(FONT, 8))
        for g in range(0, span + 1, max(1, span // 10)):
            cv.create_text(L + pw * g / span, T + ph + 10 * k, text=str(g), fill="#57606a", font=(FONT, 8))
        for j, (key, label, color) in enumerate(SERIES):
            ly = T + (10 + j * 20) * k
            cv.create_line(L + pw + 14 * k, ly, L + pw + 32 * k, ly, fill=color, width=3)
            cv.create_text(L + pw + 38 * k, ly, text=label, anchor="w", font=(FONT, 9))
            pts = []
            for log in self.history:
                v = log.get(key)
                if v is None:
                    continue
                pts += [L + pw * log["generation"] / span, T + ph * (1 - max(0, min(1, v)))]
            if len(pts) >= 4:
                cv.create_line(*pts, fill=color, width=2)
            elif len(pts) == 2:
                cv.create_oval(pts[0] - 2, pts[1] - 2, pts[0] + 2, pts[1] + 2, fill=color, outline=color)
        if not self.history:
            cv.create_text(L + pw / 2, T + ph / 2, text="Fitness over generations appears here during a run",
                           fill="#8c959f", font=(FONT, 10))

    # --------------------------------------------------------------- archive

    def _fill_archive(self):
        self.arch.delete(*self.arch.get_children())
        if not self.state:
            self.arch_count.config(text="Run a search to see every word it evaluated.")
            return
        q = self.arch_filter.get().strip().lower()
        items = [c for c in self.state.archive.values()
                 if (not self.arch_valid_only.get() or c.rules.valid) and q in c.word]
        key, rev = self._arch_sort
        getters = {"word": lambda c: c.word, "gen": lambda c: c.born, "valid": lambda c: c.rules.valid,
                   "origin": lambda c: c.op,
                   "pron": lambda c: c.rules.pron_raw, "fit": lambda c: -1 if c.fit is None else c.fit,
                   "fitness": lambda c: c.fitness, "why": lambda c: "; ".join(c.rules.reasons)}
        items.sort(key=getters[key], reverse=rev)
        for c in items[:5000]:
            why = c.reason if c.rules.valid else "; ".join(c.rules.reasons)
            self.arch.insert("", "end", tags=() if c.rules.valid else ("bad",), values=(
                c.word, c.born, (c.op or "") + (" ← " + ", ".join(c.parents) if c.parents else ""),
                "✓" if c.rules.valid else "✗", f"{c.rules.pron_raw:.2f}",
                "" if c.fit is None else f"{c.fit:.2f}", f"{c.fitness:.3f}", why))
        n_valid = sum(1 for c in self.state.archive.values() if c.rules.valid)
        self.arch_count.config(text=f"{len(self.state.archive)} evaluated · {n_valid} valid · showing {len(items)}")

    def _sort_archive(self, col):
        key, rev = self._arch_sort
        self._arch_sort = (col, not rev if key == col else col not in ("word", "why", "origin"))
        self._fill_archive()

    # --------------------------------------------------------------- checker

    def _run_check(self):
        for w in self.check_out.winfo_children():
            w.destroy()
        word = self.check_word.get().strip().lower()
        if not word.isalpha():
            ttk.Label(self.check_out, text="Enter a word made of letters only.").pack(anchor="w")
            return
        r = rules.check(word, self.check_pos.get(), float(self.v["min_pron"].get()))
        f = self.check_out
        ttk.Label(f, text=word, style="Big.TLabel").pack(anchor="w")
        ttk.Label(f, text=syllabified_ipa(word), style="IPA.TLabel").pack(anchor="w")
        verdict = "Valid new free morpheme" if r.valid else "Not acceptable"
        ttk.Label(f, text=verdict, font=(FONT, 13, "bold"),
                  foreground="#1a7f37" if r.valid else "#cf222e").pack(anchor="w", pady=(10, 6))
        for k, ok in r.checks.items():
            ttk.Label(f, text=f"{'✓' if ok else '✗'}  {CHECK_LABELS[k]}", font=(FONT, 11),
                      foreground="#1a7f37" if ok else "#cf222e").pack(anchor="w")
        ttk.Label(f, text=f"Pronounceability (spelling log-likelihood): {r.pron_raw:.2f}   "
                          f"threshold {float(self.v['min_pron'].get()):.2f}   scaled {r.pron:.2f}",
                  foreground="#57606a").pack(anchor="w", pady=(10, 0))
        if r.forms:
            ttk.Label(f, text="Inflected forms:  " + "   ".join(f"{k}: {v}" for k, v in r.forms.items()),
                      foreground="#57606a").pack(anchor="w", pady=(4, 0))
        if r.reasons:
            ttk.Label(f, text="Why it fails", style="H.TLabel").pack(anchor="w", pady=(12, 2))
            for reason in r.reasons:
                ttk.Label(f, text="•  " + reason).pack(anchor="w")


def main():
    try:  # crisp text on high-DPI Windows displays
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
