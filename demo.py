"""Reproductor de la demo y análisis local de videos."""

from __future__ import annotations

import argparse
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from detector import CACHE, SAMPLE, SAMPLE_URL, analyze, download
from interaction import analyze_interaction

NAVY = "#132220"
PAPER = "#f2f6f1"
INK = "#152724"
MUTED = "#49645c"
MINT = "#c5f3d5"
CORAL = "#a92929"
AMBER = "#73410c"


class Demo:
    def __init__(self, root, interaction_video=None):
        self.root = root
        self.capture = None
        self.photo = None
        self.frame = None
        self.events = []
        self.fps = 24.0
        self.total = 0
        self.index = 0
        self.playing = False
        self.play_started = 0.0
        self.play_from = 0
        self.generation = 0
        self.updating_seek = False
        self.messages = queue.Queue()
        self.status = tk.StringVar(value="Preparando el video de prueba…")
        self.clock = tk.StringVar(value="00.00 / 00.00 s")

        root.title("Guardería · Alerta visual")
        root.configure(bg=PAPER)
        width = min(1090, root.winfo_screenwidth() - 70)
        height = min(790, root.winfo_screenheight() - 120)
        root.geometry(f"{width}x{height}")
        root.minsize(805, 520)
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Player.Horizontal.TScale", background=NAVY, troughcolor="#344a44")
        style.configure("Analysis.Horizontal.TProgressbar", background="#39856e",
                        troughcolor="#dae8de", bordercolor="#dae8de")

        header = tk.Frame(root, bg=PAPER, padx=24, pady=13)
        header.pack(fill="x")
        tk.Label(header, text="Guardería", font=("Segoe UI", 25, "bold"),
                 bg=PAPER, fg=INK).pack(side="left")
        tk.Label(header, text="Alerta visual", font=("Segoe UI", 13), bg=PAPER,
                 fg=MUTED, padx=14).pack(side="left", pady=(9, 0))
        self.open_button = self.button(header, "Abrir otro video", self.choose_video, NAVY, "#fff")
        self.open_button.pack(side="right")
        self.interaction_button = self.button(header, "Caso 3 · Interacción", self.choose_interaction,
                                              "#f5e7cd", NAVY)
        self.interaction_button.pack(side="right", padx=(0, 8))
        self.sample_button = self.button(header, "Caso 1 · Video original", self.open_sample,
                                         "#dcece3", NAVY)
        self.sample_button.pack(side="right", padx=(0, 8))

        content = tk.Frame(root, bg=PAPER, padx=24, pady=8)
        content.pack(fill="both", expand=True)
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(0, weight=1)
        player = tk.Frame(content, bg=NAVY)
        player.grid(row=0, column=0, sticky="nsew")
        self.screen = tk.Canvas(player, highlightthickness=0, bg=NAVY)
        self.screen.pack(fill="both", expand=True)
        self.screen.bind("<Configure>", lambda event: self.draw())
        self.seek = ttk.Scale(player, from_=0, to=1, orient="horizontal",
                              command=self.scrub, style="Player.Horizontal.TScale")
        self.seek.pack(fill="x", padx=15)
        self.seek.state(["disabled"])
        controls = tk.Frame(player, bg=NAVY, padx=14, pady=10)
        controls.pack(fill="x")
        self.play_button = self.button(controls, "Reproducir", self.toggle, MINT, NAVY)
        self.play_button.pack(side="left")
        self.play_button.configure(state="disabled")
        self.restart_button = self.button(controls, "Volver al inicio", self.restart,
                                          "#30443e", "#fff")
        self.restart_button.pack(side="left", padx=8)
        self.restart_button.configure(state="disabled")
        tk.Label(controls, textvariable=self.clock, bg=NAVY, fg="#edf7f0",
                 font=("Consolas", 11)).pack(side="right")

        panel = tk.Frame(content, bg="#fff", width=272, padx=17, pady=15)
        panel.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        panel.pack_propagate(False)
        tk.Label(panel, text="Detecciones", bg="#fff", fg=INK,
                 font=("Segoe UI", 17, "bold")).pack(anchor="w")
        self.case_label = tk.Label(panel, bg="#fff", fg=MUTED, font=("Segoe UI", 10))
        self.case_label.pack(anchor="w", pady=(2, 0))
        self.signal = tk.Label(panel, text="Analizando video", bg="#e4eee7", fg=MUTED,
                               font=("Segoe UI", 11, "bold"), padx=8, pady=8, anchor="w",
                               justify="left", wraplength=218)
        self.signal.pack(fill="x", pady=(10, 4))
        tk.Label(panel, textvariable=self.status, wraplength=225, justify="left", bg="#fff",
                 fg=MUTED, font=("Segoe UI", 10)).pack(fill="x", pady=4, anchor="w")
        self.progress = ttk.Progressbar(panel, maximum=100, style="Analysis.Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=4)
        self.event_panel = tk.Frame(panel, bg="#fff")
        self.event_panel.pack(fill="both", expand=True, pady=(10, 0))
        self.legend = tk.Label(panel, justify="left", bg="#fff", fg=MUTED,
                               font=("Segoe UI", 10), wraplength=225)
        self.legend.pack(anchor="w")

        footer = tk.Label(root, text="OpenCV + MediaPipe  •  Prototipo de apoyo a la supervisión",
                          anchor="w", bg=PAPER, fg=MUTED, padx=25, pady=8,
                          font=("Segoe UI", 9))
        footer.pack(fill="x")
        self.root.after(70, self.poll)
        if interaction_video:
            self.root.after(100, lambda: self.start_analysis(interaction_video, case=3))
        else:
            self.root.after(100, self.open_sample)

    @staticmethod
    def button(parent, text, command, background, foreground):
        return tk.Button(parent, text=text, command=command, bg=background, fg=foreground,
                         activebackground=background, activeforeground=foreground, borderwidth=0,
                         padx=12, pady=7, cursor="hand2", font=("Segoe UI", 10, "bold"))

    def choose_video(self, case=2):
        title = "Caso 3 · Elegir video de interacción" if case == 3 else "Elegir video"
        selected = filedialog.askopenfilename(title=title,
            filetypes=[("Videos", "*.mp4 *.mov *.avi *.mkv *.webm"), ("Todos", "*.*")])
        if selected:
            self.start_analysis(Path(selected), case=case)

    def choose_interaction(self):
        self.choose_video(case=3)

    def open_sample(self):
        self.start_analysis(None, case=1)

    def start_analysis(self, source, case):
        self.pause()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.frame = None
        self.clock.set("00.00 / 00.00 s")
        self.draw()
        self.open_button.configure(state="disabled")
        self.sample_button.configure(state="disabled")
        self.interaction_button.configure(state="disabled")
        self.play_button.configure(state="disabled")
        self.restart_button.configure(state="disabled")
        self.seek.state(["disabled"])
        self.signal.configure(text="Analizando video", bg="#e4eee7", fg=MUTED)
        cases = {1: "Caso 1 · Pieza azul", 2: "Caso 2 · Objetos de colores variados",
                 3: "Caso 3 · Revisión de interacción"}
        self.case_label.configure(text=cases[case])
        if case == 3:
            self.status.set("Midiendo el movimiento de los brazos dentro de la zona vigilada.")
            self.legend.configure(text="Cian · brazos y zona vigilada\nÁmbar · revisar interacción")
        else:
            self.status.set("Buscando el rostro, las manos y los contornos de objetos.")
            self.legend.configure(text="Cian · labios y contorno\nVerde · puntos de los dedos\n"
                                       "Rojo · posible objeto\nÁmbar · revisar acercamiento de mano")
        self.progress["value"] = 0
        for control in self.event_panel.winfo_children():
            control.destroy()

        def run():
            try:
                input_path = source or download(SAMPLE_URL, SAMPLE)
                output = CACHE / f"caso-{case}.mp4"
                if input_path.resolve() == output.resolve():
                    output = output.with_name(output.stem + "-reanalizado.mp4")
                def progress(value):
                    self.messages.put(("progress", value))

                if case == 3:
                    events = analyze_interaction(input_path, output, progress)
                else:
                    events = analyze(input_path, output, progress, case=case)
                self.messages.put(("done", (output, events)))
            except Exception as error:
                self.messages.put(("error", str(error)))

        threading.Thread(target=run, daemon=True).start()

    def poll(self):
        while True:
            try:
                kind, data = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self.progress["value"] = round(data * 100)
            elif kind == "done":
                self.load(*data)
            elif kind == "error":
                self.open_button.configure(state="normal")
                self.sample_button.configure(state="normal")
                self.interaction_button.configure(state="normal")
                self.status.set(data)
                self.signal.configure(text="Análisis interrumpido", fg=CORAL)
                messagebox.showerror("Guardería", data)
        self.root.after(70, self.poll)

    def load(self, output, events):
        if self.capture is not None:
            self.capture.release()
        self.capture = cv2.VideoCapture(str(output))
        self.events = events
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 24
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.seek.configure(to=max(1, self.total - 1))
        self.seek.state(["!disabled"])
        for button in (self.open_button, self.sample_button, self.interaction_button,
                       self.play_button, self.restart_button):
            button.configure(state="normal")
        count = len(events)
        self.status.set(f"{count} {'evento marcado' if count == 1 else 'eventos marcados'}. "
                        "Selecciona un evento para ir a ese momento." if count else
                        "El análisis terminó sin eventos marcados.")
        event_list = tk.Listbox(self.event_panel, bg="#f3f8f4", fg=INK, borderwidth=0,
                                highlightthickness=0, font=("Segoe UI", 11),
                                activestyle="none", selectbackground=MINT, selectforeground=INK,
                                height=min(max(1, count), 8))
        if count:
            event_list.pack(fill="x")
            labels = {"objeto": "Posible objeto", "mano": "Revisar mano",
                      "interaccion": "Revisar interacción"}
            for event in events:
                event_list.insert("end", f"{labels[event.kind]}    {event.start:05.2f} s")

            def goto_event(event):
                selected = event_list.curselection()
                if selected:
                    self.pause()
                    self.show_frame(round(events[selected[0]].start * self.fps))

            event_list.bind("<<ListboxSelect>>", goto_event)
        self.show_frame(round(events[0].start * self.fps) if events else 0)

    def show_frame(self, index):
        if self.capture is None or self.total <= 0:
            return
        index = min(max(0, index), self.total - 1)
        if round(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != index:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = self.capture.read()
        if not success:
            self.pause()
            return
        self.index = index
        self.frame = frame
        seconds = index / self.fps
        self.clock.set(f"{seconds:05.2f} / {self.total / self.fps:05.2f} s")
        self.updating_seek = True
        self.seek.set(index)
        self.updating_seek = False
        active = next((event for event in self.events if event.start - 0.001 <= seconds
                       <= event.end + 0.001), None)
        if active and active.kind == "objeto":
            self.signal.configure(text="Posible objeto cerca de la boca", bg="#ffe9e5", fg=CORAL)
        elif active and active.kind == "interaccion":
            self.signal.configure(text="Revisar interacción · brazo rápido", bg="#fff1d1", fg=AMBER)
        elif active:
            self.signal.configure(text="Revisar mano cerca de la boca", bg="#fff1d1", fg=AMBER)
        else:
            self.signal.configure(text="Sin alerta activa", bg="#e4eee7", fg=MUTED)
        self.draw()

    def draw(self):
        width, height = self.screen.winfo_width(), self.screen.winfo_height()
        if width <= 1 or height <= 1:
            return
        self.screen.delete("all")
        if self.frame is None:
            self.screen.create_text(width / 2, height / 2, text="Preparando la demostración…",
                                    fill=MINT, font=("Segoe UI", 14))
            return
        image = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((width - 8, height - 8), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        self.screen.create_image(width / 2, height / 2, image=self.photo)

    def scrub(self, value):
        if not self.updating_seek:
            self.pause()
            self.show_frame(round(float(value)))

    def pause(self):
        self.playing = False
        self.generation += 1
        self.play_button.configure(text="Reproducir")

    def restart(self):
        self.pause()
        self.show_frame(0)

    def toggle(self):
        if self.playing:
            self.pause()
            return
        if self.total <= 0:
            return
        if self.index >= self.total - 1:
            self.show_frame(0)
        self.playing = True
        self.play_button.configure(text="Pausar")
        self.play_started = time.perf_counter()
        self.play_from = self.index
        self.tick(self.generation)

    def tick(self, generation):
        if not self.playing or self.generation != generation:
            return
        index = min(self.total - 1,
                    self.play_from + int((time.perf_counter() - self.play_started) * self.fps))
        if index != self.index:
            self.show_frame(index)
        if index == self.total - 1:
            self.pause()
        elif self.playing:
            self.root.after(max(12, round(500 / self.fps)), self.tick, generation)

    def close(self):
        if self.capture is not None:
            self.capture.release()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interaccion", type=Path, help="Abre un video directamente en el Caso 3.")
    arguments = parser.parse_args()
    window = tk.Tk()
    demo = Demo(window, arguments.interaccion)
    window.mainloop()
