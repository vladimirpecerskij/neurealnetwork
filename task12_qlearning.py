import numpy as np
import time

# ==========================================
# 1. СОЗДАНИЕ ИГРОВОЙ СРЕДЫ (ЛАБИРИНТ 4x4)
# ==========================================
#  — Старт (0,0), 🏆 — Цель (3,3), ⛔ — Ловушка (2,2)
# Сетка состояний от 0 до 15
print("\n[1/4] Инициализация текстовой среды Лабиринта...")

NUM_STATES = 16  # 4x4 ячейки
NUM_ACTIONS = 4  # 0: Вверх, 1: Вниз, 2: Влево, 3: Вправо

# Инициализируем Q-таблицу нулями. В ней ИИ будет хранить "ценность" каждого действия
Q_table = np.zeros((NUM_STATES, NUM_ACTIONS))

# Функция для определения следующего состояния и награды
def get_next_state_and_reward(state, action):
    row, col = state // 4, state % 4
    
    if action == 0 and row > 0: row -= 1     # Вверх
    elif action == 1 and row < 3: row += 1   # Вниз
    elif action == 2 and col > 0: col -= 1   # Влево
    elif action == 3 and col < 3: col += 1   # Вправо
    
    new_state = row * 4 + col
    
    # Награды и штрафы
    if new_state == 15:   # Добрался до цели (3,3)
        return new_state, 100, True
    elif new_state == 10: # Попал в ловушку (2,2)
        return new_state, -100, True
    else:
        return new_state, -1, False # Штраф за каждый лишний шаг (чтобы искал кратчайший путь)

# ==========================================
# 2. ГИПЕРПАРАМЕТРЫ АЛГОРИТМА
# ==========================================
alpha = 0.1    # Скорость обучения (Learning rate)
gamma = 0.9    # Коэффициент дисконтирования (важность будущих наград)
epsilon = 0.2  # Шанс случайного действия для исследования мира (Exploration)

# ==========================================
# 3. ЦИКЛ ОБУЧЕНИЯ АГЕНТА
# ==========================================
print("[2/4] Запуск обучения ИИ методом проб и ошибок (1000 игровых сессий)...")

for episode in range(1000):
    state = 0 # Начинаем всегда в левом верхнем углу
    done = False
    
    while not done:
        # Выбираем действие: либо случайное (исследование), либо лучшее из таблицы (эксплуатация)
        if np.random.rand() < epsilon:
            action = np.random.randint(NUM_ACTIONS)
        else:
            action = np.argmax(Q_table[state, :])
            
        next_state, reward, done = get_next_state_and_reward(state, action)
        
        # Магическая формула Q-learning (уравнение Белломана)
        old_value = Q_table[state, action]
        next_max = np.max(Q_table[next_state, :])
        
        # Обновляем знания ИИ
        Q_table[state, action] = old_value + alpha * (reward + gamma * next_max - old_value)
        
        state = next_state

print("[3/4] Обучение завершено!")

# ==========================================
# 4. ДЕМОНСТРАЦИЯ ИДЕАЛЬНОЙ ИГРЫ
# ==========================================
print("\n[4/4] Тестирование обученного ИИ (Поиск пути):")
state = 0
step = 1
done = False

path_map = np.full((4, 4), ". ")
path_map[0, 0] = "S "  # Старт
path_map[2, 2] = "X "  # Ловушка
path_map[3, 3] = "G "  # Цель

while not done and step < 20:
    action = np.argmax(Q_table[state, :])
    row_old, col_old = state // 4, state % 4
    
    state, reward, done = get_next_state_and_reward(state, action)
    row, col = state // 4, state % 4
    
    if not done:
        path_map[row, col] = "* "
        
    print(f"Шаг {step}: Агент перешел в ячейку ({row}, {col})")
    step += 1

print("\nКарта пройденного пути агента (* — шаги, X — ловушка, G — цель):")
for r in path_map:
    print("".join(r))
