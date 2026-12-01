import re
p = "superagent/llm/factory.py"
s = open(p, encoding="utf-8").read()
s = s.replace(
    "        pricing_config_path=(\n            project_root\n            / \"configs\"\n            / \"model_pricing.json\"\n        ),",
    "        pricing_config_path=pricing_config_path,")
if "from pathlib import Path" not in s:
    s = s.replace("import json\nimport os\n", "import json\nimport os\nfrom pathlib import Path\n", 1)
open(p, "w", encoding="utf-8").write(s)
print("patched")
