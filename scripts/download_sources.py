"""Download pinned sources into an ignored local cache. No borrower data is redistributed."""
import argparse
import subprocess
from pathlib import Path

SOURCES = {
    'bankstatemently': ('https://github.com/bankstatemently/bank-statement-parsing-benchmark.git', '2d8d31d68dcedbf9028b87f6c7df286f53a6c7de'),
    'payslips': ('https://github.com/buthaya/payslips.git', 'ec64d17fa94d876b1834760594340a058dac5106'),
    'finqa': ('https://github.com/czyssrs/FinQA.git', '0f16e2867befa6840783e58be38c9efb9229d742'),
}

def run(*args):
    subprocess.run(args, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('data/raw'))
    a = parser.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    for name, (url, revision) in SOURCES.items():
        target = a.root / name
        if not target.exists():
            run('git', 'clone', '--no-checkout', url, str(target))
        run('git', '-C', str(target), 'checkout', '--detach', revision)
        print(name, revision)

if __name__ == '__main__':
    main()
