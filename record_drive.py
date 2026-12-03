"""Scripted recording drive for dataset capture.

Run alongside `python scheduler.py --scenario openpit --log-dataset`:
drives varied viewpoints past every scene object, switches scenarios and
injects a heavy-multipath stretch so the logged dataset covers all classes.
"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:9001"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as response:
        return json.loads(response.read())


def post(path, payload):
    request = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def drive(epoch, seconds, forward=0, left=0, turn=0):
    end = time.time() + seconds
    while time.time() < end:
        post("/truck-control", {"forward": forward, "left": left, "turn": turn,
                                "scenario_epoch": epoch})
        time.sleep(0.25)


def epoch():
    return get("/status")["scenario_epoch"]


def ghost_probability(value):
    try:
        current = get("/radar-tuning")
        post("/radar-tuning", {"scenario_epoch": current["scenario_epoch"],
                               "ghost_probability": value})
        print(f"  ghost_probability -> {value}")
    except Exception as error:  # tuning is a bonus, never abort the recording
        print(f"  ghost tuning skipped: {error}")


def wait(seconds, label):
    print(f"  {label} ({seconds}s)")
    time.sleep(seconds)


if __name__ == "__main__":
    print("phase 1: openpit")
    e = epoch()
    wait(45, "parked at staging area (fresh map, machines promote)")
    print("  approach spawn machines")
    drive(e, 8, forward=1, turn=0.5)      # swing toward haul_truck_02
    drive(e, 10, forward=1)
    drive(e, 6, forward=-1)               # back off (range variety)
    drive(e, 8, forward=1, turn=-0.9)     # swing toward boulder/ore pile
    drive(e, 10, forward=1)
    wait(10, "pause near boulder")
    print("  drive to pit rim and descend")
    drive(e, 6, forward=1, turn=0.8)      # point at the pit
    drive(e, 35, forward=1)               # cross to rim, over terraces
    wait(10, "pause at rim (pit machines in view)")
    drive(e, 20, forward=1, turn=0.25)    # curve down into the pit
    drive(e, 15, forward=1, turn=-0.3)
    wait(10, "pause in pit")
    print("  ghost burst")
    ghost_probability(0.9)
    wait(45, "parked with heavy multipath")
    ghost_probability(0.35)
    drive(e, 20, forward=-1, turn=0.2)    # reverse out for more aspect angles
    wait(10, "final openpit pause")

    print("phase 2: mining")
    post("/scenario", {"name": "mining"})
    e = epoch()
    wait(40, "parked (fresh map)")
    drive(e, 25, forward=1)
    wait(10, "pause")
    drive(e, 25, forward=-1)
    drive(e, 15, forward=1, turn=1)       # turn for side-aspect returns
    wait(10, "pause")

    print("phase 3: crossing")
    post("/scenario", {"name": "crossing"})
    e = epoch()
    wait(45, "parked (crossing objects move on their own)")
    drive(e, 15, forward=1)
    wait(15, "final pause")
    print("done")
