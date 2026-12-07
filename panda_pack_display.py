"""Preview geometry for the four packing proxies. The RGB-D cameras hide this group."""
from __future__ import annotations

from panda_cup_tray_scene import add_geom

SENSOR_OBJECT_GROUP = 2
PREVIEW_OBJECT_GROUP = 4


def add_display_model(body, item):
    for part in body.findall("geom"):
        part.set("group", str(SENSOR_OBJECT_GROUP))

    def visual(name, kind, color, **geometry):
        shape = add_geom(body, f"{item.name}_view_{name}", kind, color, contype=0, conaffinity=0, mass=0, **geometry)
        shape.set("group", str(PREVIEW_OBJECT_GROUP))

    dark = (.10, .12, .15, 1)
    white = (.92, .91, .80, 1)
    if item.name == "toy_car":
        glass = (.17, .29, .38, 1)
        visual("chassis", "box", item.color, pos=(0, 0, -.005), size=(.040, .016, .009))
        visual("hood", "ellipsoid", item.color, pos=(.020, 0, .003), size=(.022, .016, .008))
        visual("windows", "ellipsoid", glass, pos=(-.008, 0, .005), size=(.026, .014, .013))
        visual("roof", "ellipsoid", item.color, pos=(-.009, 0, .013), size=(.017, .011, .006))
        for index, (x, y) in enumerate(((.027, -.017), (.027, .017), (-.027, -.017), (-.027, .017))):
            axis = (.70710678, .70710678, 0, 0)
            visual(f"wheel_{index}", "cylinder", dark, pos=(x, y, -.012), size=(.0087, .0038), quat=axis)
            visual(f"hub_{index}", "cylinder", white, pos=(x, y * 1.24, -.012), size=(.0035, .0008), quat=axis)
        for index, y in enumerate((-.010, .010)):
            visual(f"light_{index}", "box", white, pos=(.040, y, -.002), size=(.0014, .004, .0027))
    elif item.name == "hammer":
        steel = (.58, .66, .71, 1)
        visual("handle", "capsule", item.color, fromto=(-.042, 0, -.002, .027, 0, -.002), size=(.0065,))
        visual("grip", "capsule", dark, fromto=(-.041, 0, -.002, -.018, 0, -.002), size=(.008,))
        visual("head", "cylinder", steel, fromto=(.027, -.020, -.001, .027, .010, -.001), size=(.010,))
        for index, x in enumerate((.021, .033)):
            visual(f"claw_{index}", "capsule", steel, fromto=(x, .009, .001, x, .020, -.004), size=(.004,))
    elif item.name == "toothbrush":
        visual("grip", "capsule", item.color, fromto=(-.043, 0, -.010, -.014, 0, -.009), size=(.0085,))
        visual("neck", "capsule", item.color, fromto=(-.017, 0, -.009, .035, 0, -.006), size=(.0046,))
        visual("head", "ellipsoid", item.color, pos=(.037, 0, -.006), size=(.015, .009, .0048))
        for index, x in enumerate((.029, .036, .043)):
            for side, y in enumerate((-.004, .004)):
                visual(f"bristles_{index}_{side}", "capsule", white, fromto=(x, y, -.003, x, y, .009), size=(.0025,))
    else:
        visual("sole", "ellipsoid", white, pos=(0, 0, -.016), size=(.049, .021, .006))
        visual("toe", "ellipsoid", item.color, pos=(.020, 0, -.006), size=(.029, .020, .014))
        visual("ankle", "ellipsoid", item.color, pos=(-.022, 0, .001), size=(.025, .017, .017))
        visual("collar", "ellipsoid", dark, pos=(-.024, 0, .015), size=(.012, .0105, .004))
        for index, x in enumerate((-.006, .001, .008)):
            visual(f"lace_{index}", "capsule", white, fromto=(x, -.008, .011, x + .003, .008, .010), size=(.0013,))
