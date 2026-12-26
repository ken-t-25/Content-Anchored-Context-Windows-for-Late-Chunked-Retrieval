# MLDR Colab checkpoint workflow

Run the pinned MLDR Development train sweep on T4 in batches of at most 150 new shards. The original runner records its checkpoints in Colab's session storage. Download and verify a new archive after each batch before starting the next. A disconnected session can lose at most the unexported batch once the first archive has been verified locally.

## Set up the runtime

If the old runtime and its files are accessible, recover the results there first. If starting a fresh T4 session, restore the newest verified archive to `/content/csc2508_mldr_gpu`. The archive's `results/mldr-development-colab-gpu/` entries are relative to that directory. Restore `source/` into the project directory and use the pinned setup from the original benchmark notebook. Recreate the train manifest and tokenizer cache using the existing preparation steps. Use the source version expected by `run.json`, which the runner checks before resuming.

Upload `scripts/backup_mldr_colab.py` to `/content/backup_mldr_colab.py` on that same Colab runtime. Run the cell below in place of the uninterrupted sweep cell. Leave `LOCAL_SHA256` empty for the first batch on a restored runtime. The cell stages the archive for a browser download and returns after one batch.

```python
from google.colab import files
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path('/content/csc2508_mldr_gpu')
OUT = ROOT / 'results/mldr-development-colab-gpu'
BACKUP_TOOL = Path('/content/backup_mldr_colab.py')
RECEIPT = ROOT / 'backup-receipt.json'
LOCAL_SHA256 = ''  # Paste the SHA-256 verified from the completed local download.


def save_receipt(value):
    staging = RECEIPT.with_suffix('.part')
    staging.write_text(json.dumps(value), encoding='utf-8')
    staging.replace(RECEIPT)


def run_one_batch():
    assert BACKUP_TOOL.is_file(), 'Upload the backup tool first.'
    assert (OUT / 'run.json').is_file(), 'Restore the latest verified checkpoint first.'
    assert (ROOT / 'mldr-train.json').is_file(), 'Prepare the pinned train manifest first.'

    previous = json.loads(RECEIPT.read_text(encoding='utf-8')) if RECEIPT.exists() else None
    if previous and previous.get('sha256') and previous['sha256'] != LOCAL_SHA256.lower():
        print('Verify the local download and paste its SHA-256 into LOCAL_SHA256.')
        files.download(previous['archive'])
        return

    if previous is None or previous.get('sha256'):
        state = json.loads((OUT / 'progress.json').read_text(encoding='utf-8'))
        if state['status'] == 'complete':
            print('All 27 configurations are complete.')
            return
        save_receipt({'backup_required': True})
        env = dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', HF_HUB_DISABLE_PROGRESS_BARS='1')
        subprocess.run([
            sys.executable, '-u', 'scripts/run_mldr_development.py',
            '--native', str(ROOT / 'mldr-train.json'), '--out-dir', str(OUT),
            '--device', 'cuda', '--threads', '4', '--batch-size', '16', '--query-batch-size', '32',
            '--documents-per-shard', '8', '--max-attention-cells', '8388608', '--max-new-shards', '150',
        ], cwd=ROOT, env=env, check=True)

    report = json.loads(subprocess.check_output([
        sys.executable, str(BACKUP_TOOL), 'pack', str(OUT), '/content/mldr-backups',
        '--source-root', str(ROOT),
    ], text=True))
    save_receipt(report)
    print(json.dumps(report, indent=2))
    files.download(report['archive'])


run_one_batch()
```

After the download finishes, run this from the local project checkout with the path of the actual downloaded ZIP.

```powershell
python scripts/backup_mldr_colab.py verify "$HOME/Downloads/mldr-checkpoint-<run>.zip"
```

The verifier checks the archive CRC, the run identity, the expected number of queries in every completed result, and all active shard names. Compare the reported SHA-256 with the Colab cell's receipt. Keep the verified archive, paste that digest into `LOCAL_SHA256`, and run the cell again. If packaging or downloading fails, retry the backup first. If the runner itself errors, inspect `last-failure.json` and preserve any available results before retrying computation.

The backup carries completed per-query results, the active shards, the small run checkpoints, and the pinned project source. When restoring to a fresh runtime, the standard runner rebuilds the train token cache and verifies the stored run identity and embedding checksums.
