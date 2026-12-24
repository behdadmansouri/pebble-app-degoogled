"""LibriSpeech folder -> 16 kHz raw files and list.tsv: a fixed random pick of utterances of 2 to 15 s."""
import pathlib, random, subprocess, sys

root, out, count = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
items = []
for t in sorted(root.rglob("*.trans.txt")):
    for line in t.read_text().splitlines():
        uid, text = line.split(" ", 1)
        items.append((t.parent / f"{uid}.flac", text))
random.Random(1).shuffle(items)
rows = []
for flac, text in items:
    raw = out / (flac.stem + ".raw")
    subprocess.run(["sox", flac, "-r", "16000", "-c", "1", "-b", "16", "-e", "signed", raw], check=True)
    if 2 <= raw.stat().st_size / 32000 <= 15: rows.append(f"raw/{out.name}/{raw.name}\t{text}")
    if len(rows) == count: break
(out / "list.tsv").write_text("\n".join(rows) + "\n")
