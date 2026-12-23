"""Apply the phone line’s regional tests to every frame of the actual delivery."""

def passes(row):
    # video_denoise/parity.py uses all nonempty moving masks and every pair.
    controls = ("still", "cycles") if "cycles_db" in row else ("still",)
    for tag in controls:
        for key in ("_db", "_crop"):
            if not row["neo" + key] >= row[tag + key]:
                return False
        for key in ("_moving", "_mse_delta"):
            if row[tag + key] != "" and not row["neo" + key] <= row[tag + key]:
                return False
    return True
