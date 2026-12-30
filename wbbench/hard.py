"""Hard transfers derived from the frozen IK pairs. Dimensions in metres."""

from dataclasses import replace

from .scenes import Box

# Each layout is (baseline IK variant, shelf front, half aperture, headroom,
# crate front, maximum tilt in degrees). Café uses machine height for headroom.
# Fixed-base precision transfers carry an open vessel. Mobile transfers move
# a lidded container around a protruding floor crate.
LAYOUTS = {
    ("table", False): [(0, 0.49, 0.125, 0.15, None, 1.05), (6, 0.49, 0.125, 0.15, None, 1.35)],
    ("cabinet", False): [(0, 0.53, 0.115, 0.15, None, 2), (6, 0.54, 0.13, 0.16, None, 1.7)],
    ("market", False): [(0, 0.5, 0.115, 0.15, None, 2.1), (6, 0.51, 0.125, 0.16, None, 1.4)],
    ("cafe", False): [(0, 0.45, 0, 1.45, None, 2), (6, 0.45, 0, 1.45, None, 1.5)],
    ("table", True): [(0, 0.50, 0.14, 0.16, 0.01, 15), (6, 0.50, 0.14, 0.16, 0.004, 15)],
    ("cabinet", True): [(0, 0.54, 0.14, 0.16, 0.01, 15), (6, 0.54, 0.14, 0.16, 0.01, 15)],
    ("market", True): [(0, 0.50, 0.14, 0.16, 0.0, 15), (6, 0.50, 0.14, 0.16, 0.0, 15)],
    ("cafe", True): [(0, 0.46, 0, 1.42, 0.045, 15), (6, 0.465, 0, 1.35, 0.035, 12)],
    ("cowork", False): [
        (6, 0.50, 0, 1.28, None, 13),
        (8, 0.49, 0, 1.32, None, 12),
        (10, 0.48, 0, 1.35, None, 11),
        (7, 0.47, 0, 1.39, None, 10),
    ],
    ("cowork", True): [
        (6, 0.52, 0, 1.25, 0.18, 16),
        (8, 0.50, 0, 1.30, 0.15, 14),
        (10, 0.49, 0, 1.35, 0.13, 13),
        (7, 0.48, 0, 1.38, 0.115, 12),
    ],
}


def constrain(task, variant, layout):
    _, x, gap, top, crate, tilt = layout
    boxes = task.boxes.copy()
    if task.scene in ("market", "cabinet", "table"):
        for i, (_, y, z) in enumerate(task.targets):
            above_table = task.scene == "table" and i == 1
            if above_table and task.mobile:
                continue
            bottom = 0.77 if above_table else z - 0.14
            for d in (-gap - 0.04, gap):
                boxes.append(Box("jamb", (x, y + d, bottom), (0.94, y + d + 0.04, z + top)))
            boxes.append(
                Box("canopy", (x, y - gap - 0.04, z + top), (0.94, y + gap + 0.04, z + top + 0.035))
            )
            if not above_table:
                boxes.append(
                    Box("tray", (x, y - gap - 0.04, z - 0.15), (0.94, y + gap + 0.04, z - 0.115))
                )
    else:
        for i, box in enumerate(boxes):
            if box.name in ("espresso machine", "divider"):
                boxes[i] = Box(box.name, (x, *box.low[1:]), (*box.high[:2], top))
        if task.scene == "cafe" and not task.mobile:
            boxes.extend(
                [
                    Box("canopy", (0.47, -0.5, 1.45), (0.94, 0.80, 1.51)),
                    Box("panel", (0.47, 0.70, 0.765), (0.94, 0.74, 1.45)),
                    Box("panel", (0.47, -0.39, 0.765), (0.94, -0.35, 1.45)),
                ]
            )
    if crate is not None:
        boxes = [box for box in boxes if box.name != "crate"]
        boxes.append(Box("crate", (crate, -0.08, 0.0), (0.45, 0.08, 0.36)))
    return replace(task, variant=variant, boxes=boxes, tilt_deg=tilt, payload_radius=0.05)


def challenges(baseline):
    by_key = {(t.scene, t.mobile, t.variant): t for t in baseline}
    for (scene, mobile), layouts in LAYOUTS.items():
        for i, layout in enumerate(layouts):
            yield constrain(by_key[scene, mobile, layout[0]], i, layout)
