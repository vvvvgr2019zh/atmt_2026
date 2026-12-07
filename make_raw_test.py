"""Turn the prepared (pickled) test split back into raw text files,
plus a small subset for quick experiments."""
import pickle
import sentencepiece as spm

N_SUBSET = 50
BASE = "output/cz-en"

for lang in ["cz", "en"]:
    sp = spm.SentencePieceProcessor(model_file=f"{BASE}/tokenizers/{lang}-bpe-8000.model")
    with open(f"{BASE}/prepared/test.{lang}", "rb") as f:
        seqs = pickle.load(f)
    lines = [sp.Decode([int(i) for i in s if i not in (sp.eos_id(), sp.bos_id(), sp.pad_id())]) for s in seqs]
    with open(f"{BASE}/raw_test.{lang}", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(f"{BASE}/raw_test_small.{lang}", "w", encoding="utf-8") as f:
        f.write("\n".join(lines[:N_SUBSET]) + "\n")
    print(lang, len(lines), "sentences | first:", lines[0][:80])
