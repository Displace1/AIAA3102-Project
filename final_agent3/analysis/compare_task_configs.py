"""Compare the local and cluster task configs ignoring absolute paths.

The two machines keep the dataset in different places, so the config files
differ byte-for-byte for a reason that has nothing to do with the experiment.
Path-independent equality is the only comparison that answers the real
question: did the two runs ask for the same task?
"""
import json
import re
import sys

PATH_PATTERN = re.compile(r"[A-Za-z]:\\[^\"]*|/[A-Za-z0-9_.\-]+/[^\"]*")


def normalise(path):
    text = json.dumps(json.load(open(path, encoding="utf-8")), sort_keys=True)
    return json.loads(PATH_PATTERN.sub("<PATH>", text))


def flatten(node, prefix=""):
    if not isinstance(node, dict):
        return {prefix or "<root>": node}
    out = {}
    for key, value in node.items():
        out.update(flatten(value, f"{prefix}{key}."))
    return out


for task in ("task1", "task2"):
    local = normalise(f"runs_frozen/{task}/task_config.json")
    cluster = normalise(f"analysis/cluster_{task}_config.json")
    print(f"{task}: identical apart from paths -> {local == cluster}")
    if local != cluster:
        flat_a, flat_b = flatten(local), flatten(cluster)
        for key in sorted(set(flat_a) | set(flat_b)):
            if flat_a.get(key) != flat_b.get(key):
                print(f"   DIFF {key}: local={flat_a.get(key)} "
                      f"cluster={flat_b.get(key)}")
