# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.integrate import solve_ivp
#
# def duffing_oscillator(t, y, omega):
#     x, v = y  # y[0] = x (смещение), y[1] = v (скорость)
#     dxdt = v
#     dvdt = 0.3 * np.cos(omega * t) - 0.3 * v + 1 * x - 1 * x**3
#     return [dxdt, dvdt]
#
# time_span = (0, 1000)
# init_cond = (1.0, 0.0)
# sample_rate = 250
# omega_values = np.arange(0.0, 5.0, 0.05)
# max_amplitudes = []
#
#
# for omega in omega_values:
#     sol = solve_ivp(duffing_oscillator, time_span, init_cond, args=(omega,), t_eval=np.linspace(time_span[0], time_span[1], time_span[1]*sample_rate))
#     init_cond = (sol.y[0][-1], sol.y[1][-1])
#     max_amplitudes.append(np.max(np.abs(sol.y[0])))
#
# # for omega in omega_values[:-1]:
# #     sol = solve_ivp(duffing_oscillator, time_span, init_cond, args=(omega,), t_eval=np.linspace(time_span[0], time_span[1], time_span[1] * sample_rate))
# #     init_cond = (sol.y[0][-1], sol.y[1][-1])
# #     max_amplitudes.append(np.max(np.abs(sol.y[0])))
#
#
# plt.figure()
# plt.plot(omega_values, max_amplitudes, linestyle='-', linewidth=1.0)
# plt.title("АЧХ")
# plt.xlabel("Циклическая частота ω (рад/с)")
# plt.ylabel("Максимальная амплитуда")
# plt.grid()
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.signal import find_peaks


delta = 0.01
alpha = 0.9
beta = 0.01
F = 0.8
eps = 0.1


initial_conditions_increase = [1.0, 0.0]


omega_range_increase = np.arange(0.1, 2.55, 0.05)
time_range_increase = np.arange(0, 1000, 0.2)


amplitudes_increase = []
frequencies_increase = []


omega_range_descending = np.arange(2.55, 0.1, -0.05)
time_range_descending = np.arange(0, 1000, 0.2)


amplitudes_descending = []
frequencies_descending = []


def ODE(state, t, omega):
    x, v = state  # y[0] = x (смещение), y[1] = v (скорость)
    dxdt = v
    dvdt = 0.3*np.cos(omega*t) - 0.3 * v + 1* x - 1*x**3
    return [dxdt, dvdt]


for omega in omega_range_increase:
    solution = odeint(ODE, initial_conditions_increase, time_range_increase, args=(omega,))
    xi = solution[:, 0]
    peaks, _ = find_peaks(xi)
    for i in range(len(peaks)-1):
      if (np.abs(xi[peaks[i]]-xi[peaks[i-1]])<eps):
        amplitude = xi[peaks[-1]]
    amplitudes_increase.append(amplitude)
    frequencies_increase.append(omega)
    initial_conditions_increase = [xi[-1], solution[-1, 1]]


initial_conditions_descending = initial_conditions_increase

for omega in omega_range_descending:
    solution = odeint(ODE, initial_conditions_descending, time_range_descending, args=(omega,))
    xi = solution[:, 0]
    peaks, _ = find_peaks(xi)
    for i in range(len(peaks)-1):
      if (np.abs(xi[peaks[i]]-xi[peaks[i-1]])<eps):
        amplitude = xi[peaks[-1]]
    amplitudes_descending.append(amplitude)
    frequencies_descending.append(omega)
    initial_conditions_descending = [xi[-1], solution[-1, 1]]



plt.plot(frequencies_increase, amplitudes_increase, 'bo--')
plt.plot(frequencies_descending, amplitudes_descending, 's--')
plt.xlabel('w')
plt.ylabel('A')
plt.show()