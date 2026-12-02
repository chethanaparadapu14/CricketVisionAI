
import json
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent

WORK = ROOT / "work"

BASE = ROOT / "benchmark"

values = {

    "@@WORK@@": str(WORK),

    "@@BASE@@": str(BASE),

    "@@PYTHON@@": sys.executable
}


def resolve(value):

    if isinstance(value, str):

        for key, replacement in values.items():

            value = value.replace(
                key,
                replacement
            )

        return value

    if isinstance(value, list):

        return [resolve(v) for v in value]

    if isinstance(value, dict):

        return {

            resolve(k): resolve(v)

            for k, v in value.items()
        }

    return value


for template in ROOT.rglob("*.json.template"):

    data = json.loads(
        template.read_text(encoding="utf-8")
    )

    target = template.with_name(
        template.name.removesuffix(".template")
    )

    target.write_text(

        json.dumps(

            resolve(data),

            indent=2,

            ensure_ascii=False
        ),

        encoding="utf-8"
    )

(WORK / "website_runs").mkdir(exist_ok=True)

(WORK / "input_cache").mkdir(exist_ok=True)

print("Portable configuration prepared.")
