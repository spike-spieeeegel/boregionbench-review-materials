"""Portable entry for explicit physical recomputation or read-only verification."""
import argparse

from core import R
import physical_purge
import recheck_physical


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-authorized-physical', action='store_true')
    args = parser.parse_args()
    physical_purge.PARENT = R / 'parent_physical'
    if args.run_authorized_physical:
        physical_purge.run()
    else:
        recheck_physical.main()
