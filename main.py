import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import csv
import matplotlib.pyplot as plt
import seaborn as sns
from numbalsoda import lsoda_sig, lsoda, dop853
from numba import njit, cfunc


from generator.base_generator import BaseGenerator
#from preisah.hysteron import Preisah

# Параметры системы
M = 412       # масса, кг
C = 0.4    # коэффициент вязкого  демпфирования, кг/с
K1 = -1.1      # линейная жесткость, Н/м
K3 = 1    # нелинейная жесткость, Н/м^3
A = 0.62       # амплитуда силы
Omega = 1.8  # частота, рад/с

#preisah = Preisah()

# Внешняя сила
def external_force(t):
    return  A * np.cos(Omega * t)

# Уравнение осциллятора Дюффинга
# def duffing_oscillator(t, y):
#     x, v = y  # y[0] = x (смещение), y[1] = v (скорость)
#     dxdt = v
#     dvdt = 0.3*np.cos(1.2*t) - 0.3 * v + 1* x - 1*x**3
#     return [dxdt, dvdt]`

# @cfunc(lsoda_sig)
# def hyst_oscillator(t, x, v, p):
#     global preisah
#     dxdt = v
#     preisah.update(x)
#     dvdt = (1 - preisah.value**2)*v - 0.5*x
#
#     return [dxdt, dvdt]

df = pd.read_csv("/home/danila/python_projects/DataGen/signal_data/vdp_bw_signal_with_noize.csv")
plt.plot(df.iloc[100])
plt.show()

#generator = BaseGenerator(duffing_oscillator, external_force)
# generator = BaseGenerator(hyst_oscillator, external_force)
# res = generator.generate(time_span=(0, 1), init_cond=(1., 0.), sample_rate=50)
# #generator.add_noise(0.1)
# generator.plot()
# #generator.plot_hyst(preisah)
# generator.plot_amplitude_cyclic_frequency_response()
# generator.plot_phase_portrait()
#generator.save(f"/home/danila/python_projects/DataGen/test_signals/signal_{i}%.csv", 2)

#
# for i in range(50, 51):
#     generator = BaseGenerator(duffing_oscillator, external_force)
#     res = generator.generate(time_span=(3600, 7200), init_cond=(1., 0.), sample_rate=250)
#     generator.add_noise(i*0.01)
#     generator.save(f"/home/danila/python_projects/DataGen/test_signals/signal_{i}%.csv", 2)

# fft_values = np.fft.fft(res.y[0])
# fft_freqs = np.fft.fftfreq(len(fft_values), 1 / 100)
#
# # Убираем отрицательные частоты для визуализации
# positive_freqs = fft_freqs[:len(fft_freqs) // 2]
# positive_fft_values = np.abs(fft_values[:len(fft_values) // 2])
#
# # Построение спектра
# plt.figure(figsize=(10, 6))
# plt.plot(positive_freqs, positive_fft_values)
# plt.title("Спектр сигнала")
# plt.xlabel("Частота (Hz)")
# plt.ylabel("Амплитуда")
# plt.grid()
# plt.show()

#sns.lineplot(x=res.y[0], y=res.y[1], sort=False)
#plt.show()

#generator.plot()



#df = pd.read_csv("signal_40%.csv")
#print(df.head(5))

