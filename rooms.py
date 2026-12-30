"""Temporary parameter changes to the installed ViZDoom Take Cover scenario."""

import os
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path

import vizdoom as vzd

CONDITIONS = {
    "original": (False, False),
    "taper": (True, False),
    "fast": (False, True),
    "both": (True, True),
}


def scenario(taper, fast, *, speed=None):
    # Keep the encounter script, spawns, textures and lighting from the local install.
    base = (Path(vzd.scenarios_path) / "take_cover.wad").read_bytes()
    magic, count, directory = struct.unpack_from("<4sii", base)
    if magic != b"PWAD":
        raise ValueError("Expected Take Cover PWAD")
    output = bytearray(base[:12])
    entries = []

    def append(name, payload):
        entries.append(struct.pack("<ii8s", len(output), len(payload), name))
        output.extend(payload)

    for i in range(count):
        offset, length, name = struct.unpack_from("<ii8s", base, directory + 16 * i)
        name = name.rstrip(b"\0")
        payload = base[offset : offset + length]
        if taper and name == b"ZNODES":
            continue  # Force the engine to rebuild its geometry index.
        if taper and name == b"TEXTMAP":
            for old, new in [(0, 256), (768, 512)]:
                pat = f"x = -448.000;\ny = {old}.000;".encode()
                if payload.count(pat) != 1:
                    raise ValueError("Unexpected map vertices")
                payload = payload.replace(
                    pat, f"x = -448.000;\ny = {new}.000;".encode()
                )
        append(name, payload)
    speed = (13 if fast else 10) if speed is None else speed
    if not isinstance(speed, int) or not 1 <= speed <= 20:
        raise ValueError("Invalid projectile speed")
    if speed != 10:
        append(
            b"DECORATE",
            f"actor FasterBall : DoomImpBall replaces DoomImpBall {{ Speed {speed} }}\n".encode(),
        )
    struct.pack_into("<ii", output, 4, len(entries), len(output))
    return bytes(output) + b"".join(entries)


@contextmanager
def arena(condition, inspect=False, *, speed=None, analog=False):
    root = Path.cwd()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        os.chdir(tmp)
        game = vzd.DoomGame()
        try:
            game.load_config(str(Path(vzd.scenarios_path) / "take_cover.cfg"))
            if condition != "original" or speed not in (None, 10):
                path = Path(tmp) / "room.wad"
                path.write_bytes(scenario(*CONDITIONS[condition], speed=speed))
                game.set_doom_scenario_path(str(path))
            if analog:
                game.clear_available_buttons()
                game.add_available_button(vzd.Button.MOVE_LEFT_RIGHT_DELTA, 50)
            game.set_window_visible(False)
            game.set_sound_enabled(False)
            game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
            game.set_objects_info_enabled(inspect)
            game.set_sectors_info_enabled(inspect)
            game.init()
            yield game
        finally:
            game.close()
            os.chdir(root)


def check_rooms():
    """Manipulation checks with old seed 1. The learner never sees these objects."""
    import math

    import numpy as np

    import collect

    observations = {}
    for name, (taper, fast) in CONDITIONS.items():
        with arena(name, inspect=True) as game:
            collect.start(game, 1)
            state = game.get_state()
            vertices = sorted((line.x1, line.y1) for line in state.sectors[0].lines)
            bounds = [256, 512] if taper else [0, 768]
            assert [y for x, y in vertices if x == -448] == bounds
            assert [(x, y) for x, y in vertices if x != -448] == [
                (0, 0),
                (0, 768),
                (128, 0),
                (128, 768),
            ]
            spawn = sorted((o.name, o.position_x, o.position_y) for o in state.objects)
            frame = state.screen_buffer.copy()
            for tic in range(1, 90):
                collect.until(game, collect.IDLE, 1)
                balls = [
                    o
                    for o in game.get_state().objects
                    if o.name in ("DoomImpBall", "FasterBall")
                ]
                if balls:
                    break
            if not balls:
                raise ValueError("No projectile")
            ball = balls[0]
            speed = math.hypot(ball.velocity_x, ball.velocity_y)
            assert abs(speed - (13 if fast else 10)) < 0.001
            collect.start(game, 1)
            collect.until(game, collect.LEFT, 65)
            position = game.get_game_variable(vzd.GameVariable.POSITION_Y)
            observations[name] = (frame, spawn, tic, position)
            print(
                name,
                "speed",
                round(speed, 4),
                "launch",
                tic,
                "left y",
                round(position, 3),
            )
    for name, (frame, spawn, tic, position) in observations.items():
        taper, fast = CONDITIONS[name]
        same_geometry = observations["taper" if taper else "original"]
        np.testing.assert_array_equal(frame, same_geometry[0])
        assert (
            spawn == observations["original"][1] and tic == observations["original"][2]
        )
        assert position == same_geometry[3]
    assert not np.array_equal(observations["taper"][0], observations["original"][0])
    assert observations["taper"][3] < observations["original"][3]


if __name__ == "__main__":
    check_rooms()
