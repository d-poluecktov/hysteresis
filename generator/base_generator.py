from typing import (Callable,
                    Tuple,)
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from numbalsoda import lsoda_sig, lsoda, dop853
from numba import njit, cfunc

np.random.seed(42)


class BaseGenerator:

    def __init__(self, oscillator_func: Callable, external_force: Callable = lambda x: 0, ):
        self._oscillator_func = oscillator_func
        self._external_force = external_force

    def generate(self, time_span: Tuple[int, int] = (0, 3600), init_cond: Tuple[float, float] = (0., 0.), sample_rate: int = 250):
        assert time_span[0] >= 0 and time_span[1] >= time_span[0], "The start time must be greater than or equal to 0, and the end time must be greater than or equal to the start time"

        self._last_sample_rate = sample_rate
        time_eval = np.linspace(time_span[0], time_span[1], time_span[1]*sample_rate)
        #self._sol = solve_ivp(self._oscillator_func, time_span, init_cond, "RK45", time_eval)
        self._sol, success = lsoda(self._oscillator_func, init_cond, time_eval)

        return self._sol

    def add_noise(self, part_of_amplitude=0.1):
        noise_amplitude = part_of_amplitude * np.max(np.abs(self._sol.y[0]))
        noise = noise_amplitude * np.random.normal(size=self._sol.y[0].shape)
        self._sol.y[0] = self._sol.y[0] + noise

    def plot_hyst(self, preisah):
        hyst_values = [preisah.sum(val) for val in self._sol.y[0]]
        plt.title("Гистерезис")
        plt.plot(self._sol.y[0], hyst_values)
        plt.show()

    def plot(self):
        plt.title("Сигнал")
        plt.plot(self._sol.y[0])
        plt.show()

    def plot_phase_portrait(self):
        assert hasattr(self, '_sol'), "Generate signal before plotting the phase portrait"

        x = self._sol.y[0]  # Displacement (x)
        v = self._sol.y[1]  # Velocity (v = dx/dt)

        plt.figure()
        plt.plot(x, v, color="blue", linewidth=1.0)
        plt.title("Phase Portrait")
        plt.xlabel("Displacement (x)")
        plt.ylabel("Velocity (dx/dt)")
        plt.grid()
        plt.show()

    def plot_amplitude_cyclic_frequency_response(self):
        assert hasattr(self, '_sol'), "Generate signal before plotting amplitude-cyclic frequency response"

        signal = self._sol.y[0]
        n = len(signal)
        sample_rate = self._last_sample_rate
        freq = np.fft.rfftfreq(n, d=1 / sample_rate)
        spectrum = np.abs(np.fft.rfft(signal)) / n
        cyclic_freq = 2 * np.pi * freq  # Перевод частот в циклические частоты

        plt.figure()
        plt.title("Амплитудно-частотная характеристика (циклическая частота)")
        plt.plot(cyclic_freq, spectrum)
        plt.xlabel("Циклическая частота (рад/с)")
        plt.ylabel("Амплитуда")
        plt.grid()
        plt.show()

    def save(self, path_to_save: str, segment_seconds: int):
        assert self._sol, "Generate signal before save"

        segment_length = int(self._last_sample_rate*segment_seconds)
        assert segment_length <= len(self._sol.y[0])

        with open(path_to_save, mode='w', newline='') as file:
            writer = csv.writer(file)
            for i in range(0, len(self._sol.y[0]), segment_length):
                segment = self._sol.y[0][i:i + segment_length]
                if len(segment) == segment_length:
                    writer.writerow(segment)







