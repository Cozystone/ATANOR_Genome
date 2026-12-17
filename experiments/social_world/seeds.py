"""Seed ranges. Development seeds are used by the pre-check and by any tuning. The held-out range is for the final,
registered read only: nothing in this folder runs it, and test_world.py checks that the pre-check stays out of it."""

DEV_FIRST, DEV_COUNT = 720000, 256
HELD_FIRST, HELD_COUNT = 1720000, 256
DEV = range(DEV_FIRST, DEV_FIRST + DEV_COUNT)
HELD = range(HELD_FIRST, HELD_FIRST + HELD_COUNT)
