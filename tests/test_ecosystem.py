import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "ecosystem.py"


def make_fake(root):
    a = root / "SpearVM"; b = root / "brainlab"
    (a).mkdir(); (b / "artifacts").mkdir(parents=True)
    (a / "README.md").write_text("see [good](x.md) and [bad](nope.md)\nThis is TRUE: 2.0x measured.\n")
    (a / "x.md").write_text("ok\n")
    (b / "README.md").write_text("hello\n")
    (b / "artifacts" / "a.json").write_text(json.dumps({"timestamp": "1", "v": 1}))


def run(root, *args):
    return subprocess.run([sys.executable, str(TOOL), "--root", str(root), "--out", str(root / "_out"), *args], capture_output=True, text=True)


def test_links_claims_drift():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); make_fake(d)
        r = run(d, "links"); assert r.returncode == 1 and "1 broken" in r.stdout
        assert run(d, "links", "--no-fail").returncode == 0
        assert run(d, "claims").returncode == 0
        assert run(d, "drift").returncode == 0
        base = d / "baseline.json"; base.write_text((d / "_out" / "fingerprint.json").read_text())
        # same content with a new timestamp must not count as drift
        (d / "brainlab" / "artifacts" / "a.json").write_text(json.dumps({"timestamp": "2", "v": 1}))
        assert run(d, "drift", "--baseline", str(base)).returncode == 0
        (d / "brainlab" / "artifacts" / "a.json").write_text(json.dumps({"timestamp": "2", "v": 2}))
        r = run(d, "drift", "--baseline", str(base)); assert r.returncode == 1 and "CHANGED" in r.stdout


def test_xeno13_bench_audit():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rdir = d / "kernel-forge"
        (rdir / ".github" / "workflows").mkdir(parents=True)
        (rdir / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge")
        (rdir / ".github" / "workflows" / "shift-left.yml").write_text("name: SL\n")
        (rdir / ".github" / "workflows" / "bench.yml").write_text("name: bench\n")
        bdir = d / "benches"
        bdir.mkdir()
        (bdir / "kernel-forge.json").write_text(json.dumps({"kilo_pdf_bytes": 1152}))
        r = run(d, "--profile", "xeno13", "--bench-dir", str(bdir), "bench-audit")
        assert r.returncode == 0 and "1/1 MIT" in r.stdout and "1/1 Shift-Left" in r.stdout
        rep = json.loads((d / "_out" / "benchmarks.json").read_text())
        assert rep["benchmarks"]["kernel-forge"]["kilo_pdf_bytes"] == 1152


if __name__ == "__main__":
    test_links_claims_drift()
    test_xeno13_bench_audit()
    print("ok")
