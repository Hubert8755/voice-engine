"""Download the LibriSpeech test-clean speech for bench/quality.py.

Run:  python bench/fetch_librispeech.py <folder> [all]

By default, 14 utterances of each of 14 speakers. With `all`, also all the utterances of the
4 target speakers (8 minutes each, from 2 or 3 recording sessions), which the `enroll` option
of bench/quality.py needs. Use a different folder for `all`: the figures of the two sets are
not the same.
"""
import collections, json, os, sys, time, urllib.request

out, everything = sys.argv[1], sys.argv[2:] == ["all"]
os.makedirs(out, exist_ok=True)
TARGETS = {6930, 7176, 1221, 4446}
base = "https://datasets-server.huggingface.co/rows?dataset=openslr%2Flibrispeech_asr&config=clean&split=test&offset={}&length=100"
per = collections.defaultdict(list)
for off in range(0, 2700, 100) if everything else (0, 600, 1200, 1800, 2400):
    for attempt in range(5):
        try:
            d = json.load(urllib.request.urlopen(base.format(off), timeout=60))
            break
        except Exception as e:
            print("retry", off, e)
            time.sleep(5 + 10 * attempt)
    else:
        print("fail", off)
        continue
    for r in d["rows"]:
        row = r["row"]
        wanted = everything and row["speaker_id"] in TARGETS
        if wanted or (off % 600 == 0 and len(per[row["speaker_id"]]) < 14):
            per[row["speaker_id"]].append(row)
meta = {}
for spk, rows in per.items():
    for row in rows:
        fn = os.path.join(out, f"{row['id']}.flac")
        if not os.path.exists(fn):
            urllib.request.urlretrieve(row["audio"][0]["src"], fn)
        meta[row["id"]] = {"spk": spk, "text": row["text"]}
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print({k: len(v) for k, v in per.items()})
