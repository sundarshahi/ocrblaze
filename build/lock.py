"""Prints a pip requirements file with --hash lines from `pip install --dry-run --report` outputs (see lock.sh).

Usage: python3 -I lock.py REPORT.json...   (one report per platform; the hashes of every platform are merged)
"""
import json
import sys

pins = {}
for f in sys.argv[1:]:
    for i in json.load(open(f))["install"]:
        name, ver = i["metadata"]["name"], i["metadata"]["version"]
        h = i["download_info"]["archive_info"]["hashes"]["sha256"]
        key = name.lower().replace("_", "-")
        pins.setdefault(key, (ver, []))
        assert pins[key][0] == ver, f"{key}: {ver} on one platform, {pins[key][0]} on another"
        if h not in pins[key][1]:
            pins[key][1].append(h)
for key in sorted(pins):
    ver, hashes = pins[key]
    sys.stdout.write(f"{key}=={ver} \\\n" + " \\\n".join(f"    --hash=sha256:{h}" for h in hashes) + "\n")
