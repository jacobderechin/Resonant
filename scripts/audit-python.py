import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from importlib.metadata import distributions
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote
from urllib.request import urlopen


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def inspect(package: tuple[str, str, str | None]) -> list[str]:
    name, version, digest = package
    public = version.partition("+")[0] if name == "torch" else version
    if public != version:
        print(f"Checking torch {version} against the public {public} release only.")
    url = f"https://pypi.org/pypi/{quote(name, safe='')}/{quote(public, safe='')}/json"
    try:
        with urlopen(url, timeout=25) as response:
            if response.geturl() != url:
                raise ValueError("unexpected redirect")
            metadata = json.load(response)
        info = metadata["info"]
        if canonical(info["name"]) != name or info["version"] != public:
            raise ValueError("metadata does not match installed release")
        if info["yanked"]:
            raise ValueError("release withdrawn from distribution")
        if digest:
            cutoff = datetime.now(timezone.utc) - timedelta(days=7)
            if not any(
                item["digests"]["sha256"] == digest
                and item["packagetype"] == "bdist_wheel"
                and not item["yanked"]
                and item["url"].startswith("https://files.pythonhosted.org/")
                and datetime.fromisoformat(item["upload_time_iso_8601"]) <= cutoff
                for item in metadata["urls"]
            ):
                raise ValueError("missing, withdrawn or too recent wheel, or hash mismatch")
        return [
            f"{name} {version} has an active advisory {entry['id']}"
            for entry in metadata["vulnerabilities"]
            if not entry.get("withdrawn")
        ]
    except Exception as error:
        return [f"Could not verify {name} {version} ({error})"]


def main() -> int:
    base = Path(__file__).resolve().parents[1]
    if Path(sys.prefix).resolve() != (base / ".venv").resolve():
        raise SystemExit("Use the project .venv interpreter to avoid querying unrelated packages.")
    parser = argparse.ArgumentParser(
        description="Check public release metadata for this project's isolated Python environment."
    )
    parser.add_argument("--locked", action="store_true", help="Check CPU lock metadata before installation")
    args = parser.parse_args()
    if args.locked:
        packages = []
        for line in (base / "requirements-win-py312.lock").read_text(encoding="ascii").splitlines():
            if line.startswith("#") or not line:
                continue
            entry = re.fullmatch(r"([a-z0-9-]+)==([\w.]+) --hash=sha256:([0-9a-f]{64})", line)
            if not entry:
                raise SystemExit("Unsupported requirement in CPU lock")
            packages.append(entry.groups())
    else:
        packages = sorted({(canonical(d.name), d.version, None) for d in distributions()})
    installed = {name: version for name, version, _ in packages}
    if len(installed) != len(packages):
        raise SystemExit("Duplicate distributions detected")
    errors = []
    for manifest in (base / "requirements.txt", base / "scripts/python-security.txt"):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.partition("#")[0].strip()
            if not line:
                continue
            dep, version = line.split()[0].split("==")
            name = canonical(dep.partition("[")[0])
            actual = installed.get(name, "")
            if (actual.partition("+")[0] if name == "torch" else actual) != version:
                errors.append(f"Expected {dep} {version}, found {actual or 'no installed release'}")
    with ThreadPoolExecutor(max_workers=5) as pool:
        for result in pool.map(inspect, packages):
            errors.extend(result)
    for item in errors:
        print(item, file=sys.stderr)
    source = "locked wheels" if args.locked else "installed distributions"
    print(f"PyPI checked {len(packages)} {source}, {len(errors)} findings or verification errors.")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
