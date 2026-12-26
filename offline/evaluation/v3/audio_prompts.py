"""Authentic Vietnamese acoustic search queries for all 50 ESC-50 categories."""

from __future__ import annotations

ESC50_VI_QUERIES: dict[str, str] = {
    "airplane": "tiếng máy bay bay qua",
    "breathing": "tiếng thở",
    "brushing_teeth": "tiếng đánh răng",
    "can_opening": "tiếng mở lon",
    "car_horn": "tiếng còi xe ô tô",
    "cat": "tiếng mèo kêu",
    "chainsaw": "tiếng cưa máy",
    "chirping_birds": "tiếng chim hót",
    "church_bells": "tiếng chuông nhà thờ",
    "clapping": "tiếng vỗ tay",
    "clock_alarm": "tiếng đồng hồ báo thức",
    "clock_tick": "tiếng tích tắc đồng hồ",
    "coughing": "tiếng ho",
    "cow": "tiếng bò rống",
    "crackling_fire": "tiếng lửa cháy lách tách",
    "crickets": "tiếng dế kêu",
    "crow": "tiếng quạ kêu",
    "crying_baby": "tiếng em bé khóc",
    "dog": "tiếng chó sủa",
    "door_wood_creaks": "tiếng cửa gỗ kẽo kẹt",
    "door_wood_knock": "tiếng gõ cửa gỗ",
    "drinking_sipping": "tiếng uống nước húp",
    "engine": "tiếng động cơ nổ máy",
    "fireworks": "tiếng pháo hoa nổ",
    "footsteps": "tiếng bước chân",
    "frog": "tiếng ếch kêu",
    "glass_breaking": "tiếng kính vỡ",
    "hand_saw": "tiếng cưa tay",
    "helicopter": "tiếng trực thăng",
    "hen": "tiếng gà mái cục tác",
    "insects": "tiếng côn trùng kêu",
    "keyboard_typing": "tiếng gõ bàn phím",
    "laughing": "tiếng cười",
    "mouse_click": "tiếng nhấp chuột máy tính",
    "pig": "tiếng lợn kêu",
    "pouring_water": "tiếng rót nước",
    "rain": "tiếng mưa rơi",
    "rooster": "tiếng gà trống gáy",
    "sea_waves": "tiếng sóng biển vỗ",
    "sheep": "tiếng cừu kêu",
    "siren": "tiếng còi báo động xe cứu thương",
    "sneezing": "tiếng hắt hơi",
    "snoring": "tiếng ngáy ngủ",
    "thunderstorm": "tiếng sấm sét mưa giông",
    "toilet_flush": "tiếng xả nước bồn cầu",
    "train": "tiếng tàu hỏa chạy",
    "vacuum_cleaner": "tiếng máy hút bụi",
    "washing_machine": "tiếng máy giặt",
    "water_drops": "tiếng nước nhỏ giọt",
    "wind": "tiếng gió thổi",
}


def get_esc50_vi_query(category: str) -> str:
    """Return the authentic Vietnamese acoustic query for an ESC-50 class."""
    key = category.strip().lower()
    if key not in ESC50_VI_QUERIES:
        raise KeyError(f"Missing Vietnamese acoustic query for ESC-50 category: {category!r}")
    return ESC50_VI_QUERIES[key]
