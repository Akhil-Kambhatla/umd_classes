import shutil
import sys
from pathlib import Path

from huggingface_hub import constants, scan_cache_dir

targets = set(sys.argv[1:])
info = scan_cache_dir()
hashes = [rev.commit_hash for repo in info.repos if repo.repo_id in targets for rev in repo.revisions]
if hashes:
    strategy = info.delete_revisions(*hashes)
    print("freeing", strategy.expected_freed_size_str)
    strategy.execute()
xet = Path(constants.HF_HOME) / "xet"
if xet.exists():
    shutil.rmtree(xet, ignore_errors=True)
    print("removed xet cache")
