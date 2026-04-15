# Расчёт купольного дома, версия 1.0.1
# Автор: Михаил Качаргин


import numpy as np
import math
from collections import defaultdict

# ------------------------------------------------------------
# 1. Построение исходного икосаэдра
# ------------------------------------------------------------
def generate_icosahedron(radius=1.0):
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    vertices_raw = [
        (0,  1,  phi), (0,  1, -phi), (0, -1,  phi), (0, -1, -phi),
        (1,  phi, 0), (1, -phi, 0), (-1,  phi, 0), (-1, -phi, 0),
        (phi, 0,  1), (phi, 0, -1), (-phi, 0,  1), (-phi, 0, -1)
    ]
    vertices = []
    for v in vertices_raw:
        norm = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
        vn = (v[0]/norm * radius, v[1]/norm * radius, v[2]/norm * radius)
        vertices.append(vn)
    faces = [
        (0,1,4), (0,4,8), (0,8,10), (0,10,6), (0,6,1),
        (2,3,5), (2,5,9), (2,9,11), (2,11,7), (2,7,3),
        (4,1,6), (4,6,10), (4,10,8), (4,8,5), (4,5,9),
        (3,7,11), (3,11,9), (3,9,5), (3,5,1), (3,1,6),
        (10,8,11), (8,9,11), (6,10,7), (10,11,7), (6,7,1),
        (8,4,9), (4,5,9), (6,1,3), (1,5,3), (7,10,11)
    ]
    return vertices, faces

# ------------------------------------------------------------
# 2. Вспомогательные функции
# ------------------------------------------------------------
def normalize(v, target_radius):
    norm = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if norm == 0:
        return (0.0, 0.0, 0.0)
    return (v[0]/norm * target_radius, v[1]/norm * target_radius, v[2]/norm * target_radius)

def add_vertex(vertices_dict, coord, tol=1e-8):
    key = (round(coord[0]/tol)*tol, round(coord[1]/tol)*tol, round(coord[2]/tol)*tol)
    if key not in vertices_dict:
        vertices_dict[key] = len(vertices_dict)
    return vertices_dict[key]

# ------------------------------------------------------------
# 3. Разбиение грани (исправленная версия)
# ------------------------------------------------------------
def subdivide_face(vA, vB, vC, freq, radius, vertices_dict, faces_list):
    if freq == 1:
        iA = add_vertex(vertices_dict, vA)
        iB = add_vertex(vertices_dict, vB)
        iC = add_vertex(vertices_dict, vC)
        faces_list.append((iA, iB, iC))
        return

    grid = {}
    for i in range(freq+1):
        for j in range(freq+1 - i):
            u = i / freq
            w = j / freq
            v = 1.0 - u - w
            x = u*vA[0] + w*vB[0] + v*vC[0]
            y = u*vA[1] + w*vB[1] + v*vC[1]
            z = u*vA[2] + w*vB[2] + v*vC[2]
            p_norm = normalize((x, y, z), radius)
            idx = add_vertex(vertices_dict, p_norm)
            grid[(i, j)] = idx

    for i in range(freq):
        for j in range(freq - i):
            # Первый треугольник
            idx1 = grid[(i, j)]
            idx2 = grid[(i+1, j)]
            idx3 = grid[(i, j+1)]
            faces_list.append((idx1, idx2, idx3))
            # Второй треугольник (если точка (i+1, j+1) существует)
            if (i+1, j+1) in grid:
                idx1 = grid[(i+1, j)]
                idx2 = grid[(i+1, j+1)]
                idx3 = grid[(i, j+1)]
                faces_list.append((idx1, idx2, idx3))

# ------------------------------------------------------------
# 4. Построение полного геодезического купола
# ------------------------------------------------------------
def build_geodesic_dome(radius, frequency):
    base_verts, base_faces = generate_icosahedron(radius=radius)
    vertices_dict = {}
    faces_list = []
    for (iA, iB, iC) in base_faces:
        vA = base_verts[iA]
        vB = base_verts[iB]
        vC = base_verts[iC]
        subdivide_face(vA, vB, vC, frequency, radius, vertices_dict, faces_list)
    vertices = [None] * len(vertices_dict)
    for coords, idx in vertices_dict.items():
        vertices[idx] = coords
    return vertices, faces_list

# ------------------------------------------------------------
# 5. Расчёт рёбер и группировка по длинам
# ------------------------------------------------------------
def compute_edges_and_lengths(vertices, faces, tolerance=1e-6):
    edge_dict = {}
    for (i1, i2, i3) in faces:
        for (a, b) in [(i1,i2), (i2,i3), (i3,i1)]:
            key = (min(a,b), max(a,b))
            if key not in edge_dict:
                v1 = vertices[a]
                v2 = vertices[b]
                dist = math.sqrt((v1[0]-v2[0])**2 + (v1[1]-v2[1])**2 + (v1[2]-v2[2])**2)
                edge_dict[key] = dist

    unique_lengths = sorted(set(edge_dict.values()))
    groups = []
    for L in unique_lengths:
        if not groups or abs(L - groups[-1][0]) > tolerance:
            groups.append([L, 1])
        else:
            groups[-1][1] += 1

    group_centers = [grp[0] for grp in groups]

    edge_type_counts = defaultdict(int)
    edge_to_type = {}
    for (i1,i2), length in edge_dict.items():
        best_idx = 0
        best_diff = abs(length - group_centers[0])
        for idx, center in enumerate(group_centers):
            diff = abs(length - center)
            if diff < best_diff:
                best_diff = diff
                best_idx = idx
        edge_type_counts[best_idx] += 1
        edge_to_type[(i1,i2)] = best_idx

    sorted_groups = sorted([(center, count) for center, count in edge_type_counts.items()],
                           key=lambda x: x[0])
    edge_types = {}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for idx, (center, count) in enumerate(sorted_groups):
        if idx < len(letters):
            edge_types[letters[idx]] = (center, count)
        else:
            edge_types[f"Type{idx+1}"] = (center, count)

    edges = []
    for (i1,i2), length in edge_dict.items():
        grp_idx = edge_to_type[(i1,i2)]
        letter = None
        for k, (center, cnt) in edge_types.items():
            if abs(center - group_centers[grp_idx]) < tolerance:
                letter = k
                break
        edges.append((i1, i2, length, letter))

    return edges, edge_types

# ------------------------------------------------------------
# 6. Площадь поверхности и объём
# ------------------------------------------------------------
def triangle_area(v1, v2, v3):
    a = math.sqrt((v2[0]-v1[0])**2 + (v2[1]-v1[1])**2 + (v2[2]-v1[2])**2)
    b = math.sqrt((v3[0]-v2[0])**2 + (v3[1]-v2[1])**2 + (v3[2]-v2[2])**2)
    c = math.sqrt((v1[0]-v3[0])**2 + (v1[1]-v3[1])**2 + (v1[2]-v3[2])**2)
    p = (a + b + c) / 2.0
    return math.sqrt(p * (p-a) * (p-b) * (p-c))

def surface_area(vertices, faces):
    area = 0.0
    for (i1,i2,i3) in faces:
        area += triangle_area(vertices[i1], vertices[i2], vertices[i3])
    return area

def volume(vertices, faces):
    vol = 0.0
    for (i1,i2,i3) in faces:
        p1 = vertices[i1]
        p2 = vertices[i2]
        p3 = vertices[i3]
        cross = np.cross(p1, p2)
        vol += abs(np.dot(cross, p3)) / 6.0
    return vol

# ------------------------------------------------------------
# 7. Основная функция расчёта
# ------------------------------------------------------------
def calculate_dome(radius, frequency):
    print("="*60)
    print(f"РАСЧЁТ ГЕОДЕЗИЧЕСКОГО КУПОЛА")
    print(f"Радиус сферы:          {radius} м")
    print(f"Частота разбиения (v): {frequency}")
    print("="*60)

    verts, faces = build_geodesic_dome(radius, frequency)
    edges, edge_types = compute_edges_and_lengths(verts, faces)
    area = surface_area(verts, faces)
    vol = volume(verts, faces)

    num_vertices = len(verts)
    num_faces = len(faces)
    num_edges = len(edges)

    print(f"\n--- ОБЩИЕ ХАРАКТЕРИСТИКИ ---")
    print(f"Количество вершин:      {num_vertices}")
    print(f"Количество граней:      {num_faces}")
    print(f"Количество рёбер:       {num_edges}")
    print(f"Площадь поверхности:    {area:.3f} м²")
    print(f"Объём (полная сфера):   {vol:.3f} м³")
    print(f"Объём полусферы (дом):  {vol/2:.3f} м³ (приблизительно)")

    print(f"\n--- ТИПЫ ДЛИН СТЕРЖНЕЙ (рёбер) ---")
    for typ, (length, cnt) in edge_types.items():
        print(f"  Тип {typ}: длина = {length:.4f} м, количество = {cnt} шт.")

    total_bars = sum(cnt for _, cnt in edge_types.values())
    print(f"\nВсего стержней: {total_bars}")

    avg_face_area = area / num_faces
    print(f"\n--- ПАНЕЛИ ПОКРЫТИЯ ---")
    print(f"Количество треугольных панелей: {num_faces}")
    print(f"Средняя площадь одной панели:   {avg_face_area:.4f} м²")

    print("\nРасчёт завершён.")

# ------------------------------------------------------------
# 8. Запуск
# ------------------------------------------------------------
if __name__ == "__main__":
    try:
        r = float(input("Введите радиус купола (в метрах): "))
        v = int(input("Введите частоту разбиения (целое число, например 3, 4, 5): "))
        if v < 1:
            print("Частота должна быть не менее 1.")
        else:
            calculate_dome(r, v)
    except ValueError:
        print("Ошибка ввода. Пожалуйста, введите число.")
