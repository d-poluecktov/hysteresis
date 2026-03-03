import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate


class ContinuousPreisach:
    """Continuous Preisach hysteresis model with Gaussian distribution"""

    def __init__(self, mu_func=None, saturation=(-5.0, 5.0)):
        self.mu = mu_func or (lambda a, b: np.exp(-(a ** 2 + b ** 2)) / np.pi)
        self.saturation = saturation
        self.extrema =[]
        self.prev_value = None
        self.direction = None

    def _update_extrema(self, u_new):
        if self.prev_value is None:
            self.prev_value = u_new
            return

        new_dir = 'up' if u_new > self.prev_value else 'down'
        if self.direction and new_dir != self.direction:
            extremum = self.prev_value
            if new_dir == 'up':
                while self.extrema and extremum <= self.extrema[-1]:
                    self.extrema = self.extrema[:-2] if len(self.extrema) >= 2 else []
            else:
                while self.extrema and extremum >= self.extrema[-1]:
                    self.extrema = self.extrema[:-2] if len(self.extrema) >= 2 else []
            self.extrema.append(extremum)
        self.direction = new_dir
        self.prev_value = u_new

    def _everett_integral(self, u, v):
        def integrand(a, b): return self.mu(a, b)

        a_min, a_max = self.saturation
        integral, _ = integrate.dblquad(integrand, u, a_max, lambda _: -np.inf, lambda _: min(v, _))
        return integral

    def get_output(self, u):
        self._update_extrema(u)
        if not self.extrema:
            return -self._everett_integral(-np.inf, np.inf)
        output = 0.0
        sign = 1
        for i in range(0, len(self.extrema), 2):
            M = self.extrema[i]
            m_prev = self.extrema[i - 1] if i > 0 else -np.inf
            m_next = self.extrema[i + 1] if i + 1 < len(self.extrema) else np.inf
            output += sign * (self._everett_integral(M, m_next) - self._everett_integral(M, m_prev))
            sign *= -1
        return output


# Van der Pol with Preisach hysteresis parameters
# Параметры для хаотического режима
params = {
    'mu_van': 2.5,  # Усиление нелинейного демпфирования
    'lambda_': 1.0,  # Критический параметр переключения
    'omega_0': 1.0,  # Базовая частота
    'A': 4.5,  # Сильное внешнее воздействие
    'omega_forcing': 0.95,  # Рассогласование с резонансной частотой
    't_end': 500.0,  # Время для установления режима
    'dt': 0.01
}

# Настройки гистерезиса
preisach_params = {
    'saturation': (-6.0, 6.0),  # Широкий диапазон гистерезиса
    'mu_func': lambda a, b: np.exp(-(a ** 2 + b ** 2) / 1.5 ) # Широкая гауссова функция
}

# Запуск системы
model = ContinuousPreisach(**preisach_params)
t = np.arange(0, params['t_end'], params['dt'])
x = np.zeros(len(t))
y = np.zeros(len(t))
x[0] = 0.1  # Малое начальное возмущение

for i in range(len(t) - 1):
    preisach_output = model.get_output(x[i])

# Динамика с гистерезисом
damping = params['mu_van'] * (params['lambda_'] - preisach_output ** 2) * y[i]
y[i + 1] = y[i] + params['dt'] * (
        params['A'] * np.cos(params['omega_forcing'] * t[i])
        - damping
        - params['omega_0'] ** 2 * x[i]
)
x[i + 1] = x[i] + y[i] * params['dt']

# Визуализация странного аттрактора
plt.figure(figsize=(10, 6))
plt.plot(x[-4000:], y[-4000:], 'b-', lw=0.3)
plt.title("Фазовый портрет (хаотический режим)")
plt.xlabel("x")
plt.ylabel("dx/dt")
plt.grid(True)
plt.show()