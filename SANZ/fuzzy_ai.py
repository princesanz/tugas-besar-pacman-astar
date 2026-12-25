"""Sistem Inferensi Logika Fuzzy (Mamdani) untuk pengambilan keputusan Auto-Pilot Pac-Man."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class FuzzyDecision:
    """Hasil evaluasi Mamdani Fuzzy Inference System untuk 1 langkah keputusan."""

    ghost_dist: float
    power_dist: float
    threat_score: float  # 0.0 (aman) .. 100.0 (bahaya tinggi)
    mode: str            # COLLECT, SEEK_POWER, EVADE, atau HUNT_GHOST
    ghost_mf: Dict[str, float]
    power_mf: Dict[str, float]
    rule_strengths: Dict[str, float]


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Fungsi keanggotaan trapesium dengan parameter a <= b <= c <= d."""
    if x <= a and a < b:
        return 0.0
    if x >= d and c < d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    if c < x < d:
        return (d - x) / (d - c)
    return 0.0


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Fungsi keanggotaan segitiga dengan parameter a <= b <= c."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def fuzzify_ghost_distance(dist: float) -> Dict[str, float]:
    """Derajat keanggotaan jarak Manhattan ke hantu terdekat (rentang 0..20)."""
    x = max(0.0, min(20.0, float(dist)))
    return {
        "dekat": trapmf(x, 0.0, 0.0, 3.0, 6.0),
        "sedang": trimf(x, 4.0, 8.0, 12.0),
        "jauh": trapmf(x, 10.0, 14.0, 20.0, 20.0),
    }


def fuzzify_power_distance(dist: float) -> Dict[str, float]:
    """Derajat keanggotaan jarak Manhattan ke Power Pellet terdekat (rentang 0..20)."""
    x = max(0.0, min(20.0, float(dist)))
    return {
        "dekat": trapmf(x, 0.0, 0.0, 4.0, 8.0),
        "sedang": trimf(x, 5.0, 10.0, 15.0),
        "jauh": trapmf(x, 12.0, 16.0, 20.0, 20.0),
    }


def output_mf_values(z: float) -> Dict[str, float]:
    """Fungsi keanggotaan output skor ancaman pada semesta pembicaraan 0..100."""
    return {
        "aman": trapmf(z, 0.0, 0.0, 25.0, 45.0),
        "waspada": trimf(z, 30.0, 55.0, 75.0),
        "bahaya": trapmf(z, 60.0, 80.0, 100.0, 100.0),
    }


# Basis 9 aturan Mamdani: (jarak_hantu, jarak_power) -> tingkat_ancaman
FUZZY_RULES: List[Tuple[str, str, str]] = [
    ("dekat", "dekat", "waspada"),   # Hantu dekat tapi Power Pellet juga dekat -> kejar Power Pellet
    ("dekat", "sedang", "bahaya"),   # Hantu dekat & Power Pellet cukup jauh -> segera kabur
    ("dekat", "jauh", "bahaya"),     # Hantu dekat & Power Pellet jauh -> segera kabur
    ("sedang", "dekat", "waspada"),  # Hantu sedang & Power Pellet dekat -> amankan Power Pellet
    ("sedang", "sedang", "waspada"), # Keduanya sedang -> waspada / dekati Power Pellet
    ("sedang", "jauh", "aman"),      # Hantu sedang & Power Pellet jauh -> lanjut kumpulkan pelet
    ("jauh", "dekat", "aman"),       # Hantu jauh -> aman kumpulkan pelet
    ("jauh", "sedang", "aman"),      # Hantu jauh -> aman kumpulkan pelet
    ("jauh", "jauh", "aman"),        # Hantu jauh -> aman kumpulkan pelet
]


def evaluate_pacman_fuzzy(
    ghost_dist: float,
    power_dist: float,
    has_power_pellet: bool = True,
    power_active: bool = False,
) -> FuzzyDecision:
    """Menjalankan inferensi fuzzy Mamdani lengkap (fuzzifikasi, aturan, agregasi, defuzzifikasi centroid)."""
    g_dist = max(0.0, min(20.0, float(ghost_dist)))
    p_dist = max(0.0, min(20.0, float(power_dist))) if has_power_pellet else 20.0

    g_mf = fuzzify_ghost_distance(g_dist)
    p_mf = fuzzify_power_distance(p_dist)

    # 1. Evaluasi 9 aturan (AND = min) & agregasi per himpunan output (OR = max)
    strengths: Dict[str, float] = {"aman": 0.0, "waspada": 0.0, "bahaya": 0.0}
    for g_label, p_label, out_label in FUZZY_RULES:
        firing = min(g_mf[g_label], p_mf[p_label])
        if firing > strengths[out_label]:
            strengths[out_label] = firing

    # 2. Defuzzifikasi metode Centroid (Center of Gravity) pada grid diskrit z = 0..100
    num = 0.0
    den = 0.0
    for zi in range(0, 101):
        z = float(zi)
        out_mfs = output_mf_values(z)
        mu_agg = max(
            min(strengths["aman"], out_mfs["aman"]),
            min(strengths["waspada"], out_mfs["waspada"]),
            min(strengths["bahaya"], out_mfs["bahaya"]),
        )
        num += z * mu_agg
        den += mu_agg

    threat_score = (num / den) if den > 1e-9 else 0.0

    # 3. Pemetaan skor ancaman crisp ke mode perilaku Auto-Pilot
    if power_active:
        mode = "HUNT_GHOST"
    elif threat_score >= 65.0:
        mode = "EVADE"
    elif threat_score >= 40.0 and has_power_pellet:
        mode = "SEEK_POWER"
    else:
        mode = "COLLECT"

    return FuzzyDecision(
        ghost_dist=g_dist,
        power_dist=p_dist,
        threat_score=round(threat_score, 2),
        mode=mode,
        ghost_mf=g_mf,
        power_mf=p_mf,
        rule_strengths=strengths,
    )
