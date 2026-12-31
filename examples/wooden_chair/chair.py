"""Stylised wooden chair with metal foot caps.

Build-script contract (see docs/AUTHORING.md):
  * runs in an empty scene, units are metres, Z is up, the floor is at Z=0
  * globals provided: PARAMS (dict from job.source.params), ASSET_NAME, cbkit
  * just create mesh objects; the pipeline applies modifiers, bakes and exports
"""

import math

seat_h = PARAMS.get("seat_height", 0.45)
w = PARAMS.get("width", 0.44)
d = PARAMS.get("depth", 0.42)
leg = 0.035
back_h = PARAMS.get("back_height", 0.42)

# One material per grain direction so the procedural grain follows each part's length.
oak = cbkit.wood("oak", light="#c99a63", dark="#8a5a2e", grain_axis="X")
walnut_z = cbkit.wood("walnut_vertical", light="#7a5233", dark="#3f2716", grain_axis="Z")
walnut_x = cbkit.wood("walnut_horizontal", light="#7a5233", dark="#3f2716", grain_axis="X")
steel = cbkit.metal("steel", color="#9a9ca1", roughness=0.35)

# Seat
seat = cbkit.box("seat", size=(w, d, 0.035), location=(0, 0, seat_h), material=oak)
cbkit.bevel(seat, width=0.006, segments=3)

# Legs (slightly splayed) + caps
for sx in (-1, 1):
    for sy in (-1, 1):
        x, y = sx * (w / 2 - leg), sy * (d / 2 - leg)
        lg = cbkit.box(f"leg_{sx}_{sy}", size=(leg, leg, seat_h), location=(x, y, seat_h / 2),
                       rotation=(math.radians(-2 * sy), math.radians(2 * sx), 0), material=walnut_z)
        cbkit.bevel(lg, width=0.004, segments=2)
        cbkit.cylinder(f"cap_{sx}_{sy}", radius=leg * 0.62, depth=0.012, location=(x, y, 0.006),
                       vertices=24, material=steel)

# Stretchers
for sy in (-1, 1):
    s = cbkit.box(f"stretcher_{sy}", size=(w - 2 * leg, 0.02, 0.025),
                  location=(0, sy * (d / 2 - leg), seat_h * 0.35), material=walnut_x)
    cbkit.bevel(s, width=0.003, segments=2)

# Back posts and slats
for sx in (-1, 1):
    p = cbkit.box(f"post_{sx}", size=(leg, leg, back_h), location=(sx * (w / 2 - leg), d / 2 - leg,
                                                                       seat_h + back_h / 2), material=walnut_z)
    cbkit.bevel(p, width=0.004, segments=2)
for i in range(3):
    z = seat_h + back_h * (0.45 + i * 0.22)
    slat = cbkit.box(f"slat_{i}", size=(w - 2 * leg, 0.018, 0.06), location=(0, d / 2 - leg, z), material=oak)
    cbkit.bevel(slat, width=0.004, segments=2)
